"""The "optimal machine" baseline: HMM forward filters (no LLM, no API, CPU-only).

Two variants, both strictly point-in-time (they see only returns up to step t,
exactly like the LLM):

1. ``OracleFilter`` -- knows the world's TRUE physics (the config parameters) but
   NOT the current hidden regime; it must infer the mood from the tape via the
   Bayes forward filter. This is the mathematical ceiling for any tape-reader:
   no forecaster without regime knowledge can systematically beat it. The gap
   between it and the answer key (p_true) is the genuinely unknowable part.

2. ``FittedHMM`` -- the realistic quant: learns the physics itself from a long
   training path (Baum-Welch / EM, Gaussian emissions), then runs the same
   forward filter. Trained on a SEPARATE seed so evaluation stays out-of-sample.

Both emit, at every step t, the probability that the next bar closes up --
directly comparable to the LLM's forecast and to p_true.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.stats import norm

from .config import Config, DEFAULT_CONFIG

_SIGMA_FLOOR = 1e-4

# Fit-health plausibility rails for per-bar (weekly) log returns. Deliberately
# loose -- a healthy fit on any Delphi world sits an order of magnitude inside
# them (true |mu| <= 4%, true sigma <= 6% + ~11% jump sd absorbed into the fat
# state) -- so a trip means the EM landed somewhere physically absurd.
_MU_PLAUSIBLE = 0.20
_SIG_PLAUSIBLE = 0.50


def _phi(x: np.ndarray, mu: float, var: float) -> np.ndarray:
    return np.exp(-0.5 * (x - mu) ** 2 / var) / np.sqrt(2 * np.pi * var)


class OracleFilter:
    """Bayes forward filter under the TRUE generator parameters.

    In the aging world (cfg.semi_markov) the hidden state is (regime, age), so
    the filter runs over the EXPANDED state space. Because each regime's hazard
    saturates at its hazard_ramp, capping the age coordinate there loses
    nothing: this filter is exact in both worlds, and remains the mathematical
    ceiling for any tape-reader.
    """

    def __init__(self, cfg: Config = DEFAULT_CONFIG):
        self.T = np.asarray(cfg.transition_matrix, float)
        self.mu = np.array([r.mu for r in cfg.regimes])
        self.sig = np.array([r.sigma for r in cfg.regimes])
        self.lam = np.array([r.lambda_ for r in cfg.regimes])
        self.jmu, self.jsig = cfg.jump_mu, cfg.jump_sigma
        # P(next return >= 0 | next regime k): mixture of no-jump / one-jump
        self.u = ((1 - self.lam) * norm.cdf(self.mu / self.sig)
                  + self.lam * norm.cdf((self.mu + self.jmu)
                                        / np.sqrt(self.sig ** 2 + self.jsig ** 2)))
        self.semi_markov = cfg.semi_markov
        if self.semi_markov:
            self._build_aging_chain(cfg)

    def _build_aging_chain(self, cfg: Config) -> None:
        """Expanded-state Markov chain over (regime, age), age capped at the
        hazard saturation point (exact, see class docstring). Geometric regimes
        inside an aging config collapse to a single (i, 1) self-loop state."""
        states = []
        for i, r in enumerate(cfg.regimes):
            states += [(i, a) for a in range(1, max(r.hazard_ramp, 1) + 1)]
        idx = {s: j for j, s in enumerate(states)}
        n = len(states)
        A = np.zeros((n, n))
        for (i, a), j in idx.items():
            h = cfg.hazard(i, a)
            for k, w in enumerate(cfg.exit_row(i)):
                if w > 0:
                    A[j, idx[(k, 1)]] += h * w
            cap = max(cfg.regimes[i].hazard_ramp, 1)
            A[j, idx[(i, min(a + 1, cap))]] += 1.0 - h
        self._A = A
        self._state_regime = np.array([i for i, _ in states])
        # the generator starts at a uniform regime with age 1
        self._b0 = np.zeros(n)
        for i in range(cfg.n_regimes):
            self._b0[idx[(i, 1)]] = 1.0 / cfg.n_regimes

    def _emission(self, r: float) -> np.ndarray:
        """Likelihood of return r under each regime's mixture (no-jump / one-jump)."""
        var = self.sig ** 2
        jvar = var + self.jsig ** 2
        return (
            (1 - self.lam) * np.exp(-0.5 * (r - self.mu) ** 2 / var) / np.sqrt(2 * np.pi * var)
            + self.lam * np.exp(-0.5 * (r - (self.mu + self.jmu)) ** 2 / jvar) / np.sqrt(2 * np.pi * jvar)
        )

    def filter_path(self, returns: np.ndarray) -> np.ndarray:
        """For each t, P(next bar up | returns[0..t]). Point-in-time by construction."""
        if self.semi_markov:
            A, reg, b = self._A, self._state_regime, self._b0.copy()
            u_state = self.u[reg]
            out = np.empty(len(returns))
            for t, r in enumerate(returns):
                prior = b @ A                 # (regime, age) evolved, then emitted r
                post = prior * self._emission(float(r))[reg]
                s = post.sum()
                b = post / s if s > 0 else self._b0.copy()
                out[t] = (b @ A) @ u_state    # evolve again, then the up-probability
            return out
        K = len(self.mu)
        b = np.full(K, 1.0 / K)
        out = np.empty(len(returns))
        for t, r in enumerate(returns):
            prior = b @ self.T            # regime may have transitioned, then emitted r
            post = prior * self._emission(float(r))
            s = post.sum()
            b = post / s if s > 0 else np.full(K, 1.0 / K)
            out[t] = (b @ self.T) @ self.u  # transition again, then the up-probability
        return out

    def beliefs(self, returns: np.ndarray) -> np.ndarray:
        """Posterior regime beliefs at each t (for diagnostics). In the aging
        world the expanded posterior is collapsed back to regimes (ages summed)
        so the output shape matches the v1 diagnostics."""
        K = len(self.mu)
        if self.semi_markov:
            A, reg, b = self._A, self._state_regime, self._b0.copy()
            out = np.empty((len(returns), K))
            for t, r in enumerate(returns):
                prior = b @ A
                post = prior * self._emission(float(r))[reg]
                s = post.sum()
                b = post / s if s > 0 else self._b0.copy()
                out[t] = np.bincount(reg, weights=b, minlength=K)
            return out
        b = np.full(K, 1.0 / K)
        out = np.empty((len(returns), K))
        for t, r in enumerate(returns):
            prior = b @ self.T
            post = prior * self._emission(float(r))
            s = post.sum()
            b = post / s if s > 0 else np.full(K, 1.0 / K)
            out[t] = b
        return out


@dataclass
class HMMParams:
    T: np.ndarray      # KxK transitions
    mu: np.ndarray     # K means
    sig: np.ndarray    # K stds
    pi: np.ndarray     # K initial distribution
    loglik: float
    # fit-health bookkeeping (defaults keep params cached before this existed loadable)
    converged: bool = True   # did EM meet the loglik tolerance before iters ran out?
    n_iter: int = 0          # EM iterations actually used (of the winning restart)


def fit_health(params: HMMParams) -> dict:
    """Lightweight sanity report on a fit: convergence status, iterations,
    final log-likelihood, plus loose plausibility rails on the fitted
    parameters. ``ok`` is False -- and ``warnings`` says why, in plain
    English -- when the EM did not converge or a parameter landed far outside
    anything a weekly-return world could produce."""
    warns: list = []
    if not params.converged:
        warns.append(f"EM did not converge ({params.n_iter} iterations, "
                     f"final loglik {params.loglik:.1f})")
    finite = (np.isfinite(params.loglik)
              and all(np.all(np.isfinite(a)) for a in (params.T, params.mu,
                                                       params.sig, params.pi)))
    if not finite:
        warns.append("non-finite fitted parameters or log-likelihood")
    else:
        bad_mu = np.flatnonzero(np.abs(params.mu) > _MU_PLAUSIBLE)
        if bad_mu.size:
            warns.append(f"implausible per-bar drift (|mu| > {_MU_PLAUSIBLE}) in "
                         f"state(s) {bad_mu.tolist()}: {np.round(params.mu[bad_mu], 4).tolist()}")
        bad_sig = np.flatnonzero(params.sig > _SIG_PLAUSIBLE)
        if bad_sig.size:
            warns.append(f"implausible per-bar vol (sigma > {_SIG_PLAUSIBLE}) in "
                         f"state(s) {bad_sig.tolist()}: {np.round(params.sig[bad_sig], 4).tolist()}")
        collapsed = np.flatnonzero(params.sig <= _SIGMA_FLOOR * (1 + 1e-9))
        if collapsed.size:
            warns.append(f"state(s) {collapsed.tolist()} collapsed to the sigma floor "
                         f"(degenerate emission)")
    return {
        "ok": not warns,
        "converged": bool(params.converged),
        "n_iter": int(params.n_iter),
        "loglik": float(params.loglik),
        "warnings": warns,
    }


def fit_hmm(returns: np.ndarray, K: int = 5, iters: int = 1000,
            restarts: int = 3, seed: int = 0) -> HMMParams:
    """Baum-Welch EM for a Gaussian-emission HMM (jumps get absorbed into the
    fat-sigma state). Pure numpy, scaled forward-backward.

    ``iters`` is a safety cap, not a budget: the loop breaks at the loglik
    tolerance, which the standard 20k-bar training path hits around iteration
    ~350. The old cap of 100 truncated the fit mid-climb and cost the quant
    ~27 points of signal capture (summary.md section 18); a fit that still
    hits the cap is flagged not-converged and warns via fit_health."""
    r = np.asarray(returns, float)
    n = len(r)
    rng = np.random.default_rng(seed)
    best: Optional[HMMParams] = None

    for _ in range(restarts):
        # init: quantile-split means/stds + sticky transitions
        q = np.array_split(np.sort(r), K)
        mu = np.array([np.mean(b) for b in q]) + rng.normal(0, 1e-3, K)
        sig = np.maximum([np.std(b) for b in q], 5 * _SIGMA_FLOOR)
        T = np.full((K, K), 0.1 / (K - 1)); np.fill_diagonal(T, 0.9)
        pi = np.full(K, 1.0 / K)
        prev_ll = -np.inf
        converged, n_iter = False, 0

        for n_iter in range(1, iters + 1):
            e = np.empty((n, K))
            for k in range(K):
                e[:, k] = _phi(r, mu[k], sig[k] ** 2)
            e = np.maximum(e, 1e-300)

            # scaled forward
            alpha = np.empty((n, K)); c = np.empty(n)
            a = pi * e[0]; c[0] = a.sum(); alpha[0] = a / c[0]
            for t in range(1, n):
                a = (alpha[t - 1] @ T) * e[t]
                c[t] = a.sum(); alpha[t] = a / c[t]
            ll = float(np.log(c).sum())

            # scaled backward
            beta = np.empty((n, K)); beta[-1] = 1.0
            for t in range(n - 2, -1, -1):
                beta[t] = (T @ (e[t + 1] * beta[t + 1])) / c[t + 1]

            gamma = alpha * beta
            gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)

            # transition expected counts
            num = np.zeros((K, K))
            for t in range(n - 1):
                x = np.outer(alpha[t], e[t + 1] * beta[t + 1]) * T / c[t + 1]
                num += x
            T = num / np.maximum(num.sum(axis=1, keepdims=True), 1e-300)

            w = gamma.sum(axis=0)
            mu = (gamma * r[:, None]).sum(axis=0) / np.maximum(w, 1e-300)
            var = (gamma * (r[:, None] - mu) ** 2).sum(axis=0) / np.maximum(w, 1e-300)
            sig = np.maximum(np.sqrt(var), _SIGMA_FLOOR)
            pi = gamma[0]

            if abs(ll - prev_ll) < 1e-7 * max(1.0, abs(ll)):
                converged = True
                break
            prev_ll = ll

        if best is None or ll > best.loglik:
            best = HMMParams(T=T, mu=mu, sig=sig, pi=pi, loglik=ll,
                             converged=converged, n_iter=n_iter)
    return best


class FittedHMM:
    """Forward filter under EM-fitted parameters (the quant who learned from data).

    Every instance carries ``self.health`` (see :func:`fit_health`); an unhealthy
    fit warns LOUDLY at construction so no run can silently grade against a
    broken quant baseline. Pass the dict to ``build_report(..., fit_health=)``
    to stamp the same warning into the report itself."""

    def __init__(self, params: HMMParams):
        self.p = params
        self.health = fit_health(params)
        if not self.health["ok"]:
            warnings.warn(
                "FittedHMM fit-health check FAILED -- fitted-quant numbers may be "
                "unreliable: " + "; ".join(self.health["warnings"]),
                RuntimeWarning, stacklevel=2)
        self.u = norm.cdf(params.mu / params.sig)  # Gaussian model: P(next ret >= 0 | k)

    @classmethod
    def train(cls, cfg: Config = DEFAULT_CONFIG, *, train_length: int = 20_000,
              K: int = 5, seed_offset: int = 999_983) -> "FittedHMM":
        """Train on a long path from a DIFFERENT seed (out-of-sample by construction)."""
        import dataclasses
        from .generator import generate_path
        tcfg = dataclasses.replace(cfg, path_length=train_length, seed=cfg.seed + seed_offset)
        train_path = generate_path(tcfg)
        return cls(fit_hmm(train_path.log_returns(), K=K))

    def filter_path(self, returns: np.ndarray) -> np.ndarray:
        K = len(self.p.mu)
        T, mu, sig = self.p.T, self.p.mu, self.p.sig
        b = np.full(K, 1.0 / K)
        out = np.empty(len(returns))
        for t, r in enumerate(returns):
            prior = b @ T
            like = np.exp(-0.5 * (r - mu) ** 2 / sig ** 2) / np.sqrt(2 * np.pi * sig ** 2)
            post = prior * like
            s = post.sum()
            b = post / s if s > 0 else np.full(K, 1.0 / K)
            out[t] = (b @ T) @ self.u
        return out
