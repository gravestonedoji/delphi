"""Delphi configuration — every dial in one place (spec section 9).

A ``config.py`` dataclass is used instead of ``config.toml`` because the target
runtime is Python 3.10 (no stdlib ``tomllib``) and this keeps the harness
dependency-free. The single ``DEFAULT_CONFIG`` instance at the bottom is the
canonical world; tests and the CLI import it.

The generator's answer key, the baselines, and the prompt must ALL read the
same fields (especially ``tie_rule``) so the numbers are comparable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence


@dataclass(frozen=True)
class Regime:
    """One hidden market regime.

    ``lambda_`` is the regime's OWN jump rate (probability of a jump on a step
    spent in this regime). Calm regimes get a tiny rate; turbulent regimes a
    large one. This per-regime rate is what makes shocks *cluster*.

    SEMI-MARKOV AGING (world v2, opt-in): when ``hazard_ramp`` (M) > 0, the
    regime's exit probability grows with its age a (consecutive steps spent in
    it):  h(a) = hazard_sat * min(a, M) / M.  Young regimes are hard to kill,
    old ones increasingly likely to end — and the SATURATION at age M is what
    keeps the expanded-state Bayes filter exact rather than approximate. With
    both fields at their defaults the regime is geometric (v1 behavior:
    h(a) = 1 - T[i][i] for every age). The exit DIRECTION always follows the
    renormalized off-diagonal of the transition row, so the rug-pull structure
    is shared between both worlds.
    """

    name: str
    mu: float       # diffusion drift of the per-step log-return
    sigma: float    # diffusion volatility (must be > 0)
    lambda_: float  # jump rate in [0, 1] (P of a jump while in this regime)
    turbulent: bool = False  # is this a "fragile" regime, for the report slice?
    hazard_ramp: int = 0     # M: age at which the exit hazard saturates (0 = geometric)
    hazard_sat: float = 0.0  # h(M): the saturated exit probability


@dataclass(frozen=True)
class Config:
    # --- the world ---------------------------------------------------------
    regimes: Sequence[Regime]
    # transition_matrix[i][k] = P(regime i -> regime k) on a step; rows sum to 1
    transition_matrix: Sequence[Sequence[float]]

    # jump size is GLOBAL (same everywhere); only the frequency (lambda) varies
    jump_mu: float       # mean of the jump log-return
    jump_sigma: float    # std of the jump log-return

    # --- conventions -------------------------------------------------------
    # ">=" : flat counts as "up". The answer key, baselines, and prompt all
    # read this one field.
    tie_rule: str = ">="

    # --- forecaster / run knobs -------------------------------------------
    window: int = 120              # rolling bars shown to the model
    prompt_mode: str = "market"    # "market" (default) | "abstract" (deferred)
    model: str = "deepseek/deepseek-v4-pro"  # OpenRouter model id
    max_steps: int = 200           # hard cap on LLM calls per run
    path_length: int = 4000        # total steps to generate
    seed: int = 1234
    # OpenRouter reasoning-effort dial ("" = provider default / omit the param).
    # Same weights, different thinking budget — see run_dial.py.
    reasoning_effort: str = ""

    def __post_init__(self) -> None:
        n = len(self.regimes)
        if n == 0:
            raise ValueError("need at least one regime")
        T = self.transition_matrix
        if len(T) != n or any(len(row) != n for row in T):
            raise ValueError("transition_matrix must be square, len == #regimes")
        for i, row in enumerate(T):
            s = sum(row)
            if abs(s - 1.0) > 1e-9:
                raise ValueError(f"transition_matrix row {i} sums to {s}, not 1")
            if any(p < 0 for p in row):
                raise ValueError(f"transition_matrix row {i} has a negative entry")
        for r in self.regimes:
            if r.sigma <= 0:
                raise ValueError(f"regime {r.name!r} has non-positive sigma")
            if not (0.0 <= r.lambda_ <= 1.0):
                raise ValueError(f"regime {r.name!r} lambda_ out of [0,1]")
            if r.hazard_ramp < 0:
                raise ValueError(f"regime {r.name!r} hazard_ramp must be >= 0")
            if r.hazard_ramp > 0 and not (0.0 < r.hazard_sat <= 1.0):
                raise ValueError(f"regime {r.name!r} needs hazard_sat in (0,1] when aging")
        if self.tie_rule not in (">=", ">"):
            raise ValueError("tie_rule must be '>=' or '>'")

    @property
    def n_regimes(self) -> int:
        return len(self.regimes)

    @property
    def regime_names(self) -> List[str]:
        return [r.name for r in self.regimes]

    # --- semi-Markov aging (world v2) helpers ------------------------------

    @property
    def semi_markov(self) -> bool:
        """True when any regime has an aging exit hazard (world v2)."""
        return any(r.hazard_ramp > 0 for r in self.regimes)

    def hazard(self, regime_index: int, age: int) -> float:
        """P(the regime ends on the next step | it has lasted ``age`` steps).

        Aging regimes ramp linearly to ``hazard_sat`` at age ``hazard_ramp``
        and stay there; geometric regimes return the constant 1 - T[i][i].
        """
        r = self.regimes[regime_index]
        if r.hazard_ramp > 0:
            return r.hazard_sat * min(age, r.hazard_ramp) / r.hazard_ramp
        return 1.0 - self.transition_matrix[regime_index][regime_index]

    def exit_row(self, regime_index: int) -> List[float]:
        """Where the regime goes WHEN it ends: the renormalized off-diagonal
        of its transition row (zero weight on staying). Shared by both worlds.
        """
        row = self.transition_matrix[regime_index]
        off = [0.0 if k == regime_index else row[k] for k in range(len(row))]
        s = sum(off)
        if s <= 0:
            raise ValueError(f"regime {regime_index} has no exit transitions")
        return [x / s for x in off]


# -- the canonical default world: the DIRTY world (WEEKLY bars) ------------
#
# ONE BAR = ONE WEEK. All drifts/vols are weekly-scale and all dwell times are
# in weeks, so durations read like real markets. Five regimes with strong,
# conflicting personalities: trends are real and persistent so the tape genuinely
# LOOKS forecastable -- and then, with a small known probability, the world
# rug-pulls (euphoria -> crash, or bull -> bear) for no reason any chart could
# reveal. That apparent irrationality is a hidden regime flip: insane to the
# forecaster, a known T[i,k] to us -- the only honest way to inject "insanity"
# without breaking the answer key.
#
# Durations follow the realistic ordering "stairs up, elevator down": the BULL
# leg (~90 weeks, ~1.7yr) clearly outlasts the BEAR (~38 weeks, ~9mo, 2022-shaped),
# while euphoria/crash are brief. p_true spans ~0.30..0.72.
#
# Regime order: euphoria, bull, chop, bear, crash
DEFAULT_CONFIG = Config(
    regimes=[
        # name        mu(wk)   sigma(wk) lambda turbulent
        # Jumps are concentrated in CRASH (high lambda). Calm regimes keep only a
        # whisper of tail risk, so the downward-biased jump doesn't constantly drag
        # the long-run trend down -- the market compounds up at a realistic pace.
        Regime("euphoria", 0.018,  0.030,  0.015, turbulent=False),  # melt-up blow-off, ~8wk
        Regime("bull",     0.004,  0.020,  0.006, turbulent=False),  # long steady climb, ~90wk
        Regime("chop",     0.000,  0.018,  0.012, turbulent=False),  # sideways, ~16wk
        # bear: 2022-shaped. ~-25% over ~38 weeks => weekly drift ln(0.75)/38 ~ -0.0076.
        # Elevated (not crash) vol, low jump rate -- it bleeds on drift over months,
        # not single-week crashes. The damage is cumulative.
        Regime("bear",     -0.0076, 0.030, 0.012, turbulent=True),   # grinding bear, ~38wk
        # crash: short & violent (COVID / Liberation Day) -- a different animal.
        # A few brutal weeks, heavy jumps, then a V-recovery.
        Regime("crash",    -0.040,  0.060, 0.40, turbulent=True),    # panic, ~3wk
    ],
    # Self-transition (diagonal) sets average dwell = 1/(1-p_self), in WEEKS:
    #   bull 0.989 ~90wk,  bear 0.974 ~38wk,  chop 0.9375 ~16wk,
    #   euphoria 0.875 ~8wk,  crash 0.667 ~3wk.
    # Bear share ~= (entry rate) x (dwell): bull rarely rolls over, so although the
    # bear is long once entered, it stays a minority of history and never out-weighs
    # the dominant bull.
    transition_matrix=[
        # to:    euphoria  bull     chop     bear     crash
        [0.875,  0.0600, 0.0200,  0.0050,  0.0400],  # euphoria: short top; often collapses to crash
        [0.0040, 0.9890, 0.0030,  0.0025,  0.0015],  # bull: long climb; rarely rolls into a bear
        [0.0080, 0.0300, 0.9375,  0.0200,  0.0045],  # chop: sideways; resolves up or down
        [0.0000, 0.0180, 0.0050,  0.9737,  0.0033],  # bear: ~9mo grind, slow recovery to bull
        [0.0600, 0.2000, 0.0400,  0.0330,  0.6670],  # crash: V-recovers, or capitulates into a bear
    ],
    jump_mu=-0.050,   # downward-biased weekly shocks; mostly fire inside crashes
    jump_sigma=0.110,
)


# -- world v2: SEMI-MARKOV AGING ("stairs wear out") -------------------------
#
# Same five personalities, same drifts/vols/jumps, same exit DIRECTIONS (the
# renormalized off-diagonals of the v1 matrix, so euphoria can still rug-pull
# straight into crash) — but dwell times now AGE: a regime is nearly immortal
# when young and increasingly likely to die past its typical lifespan, instead
# of facing the same memoryless coin every week. ``hazard_sat`` per regime was
# solved numerically (bisection on the closed-form mean-dwell sum) so that the
# MEAN dwell matches v1 exactly; only the dwell SHAPE changes:
#
#   regime     M (sat age)  hazard_sat   h(age=1)   mean dwell (= v1)
#   euphoria        8         0.2055      0.0257        8.0 wk
#   bull           91         0.0194      0.0002       90.9 wk
#   chop           16         0.1067      0.0067       16.0 wk
#   bear           38         0.0459      0.0012       38.0 wk
#   crash           3         0.4861      0.1620        3.0 wk
#
# Because mean dwells and exit rows are preserved, regime shares and the
# long-run compounding stay ~v1; what changes is that durations become
# forecastable from age — exactly the structure a calendar-aware forecaster
# (or the exact aging filter in hmm.py) can exploit and an HMM cannot.
# NOTE: v2 p_true depends on (regime, age), so graded results are NOT
# comparable with v1 runs. The aging gate in tests/test_answer_key.py must
# pass before any LLM run uses this world.
AGING_CONFIG = Config(
    regimes=[
        Regime("euphoria", 0.018,  0.030,  0.015, turbulent=False,
               hazard_ramp=8, hazard_sat=0.2055),
        Regime("bull",     0.004,  0.020,  0.006, turbulent=False,
               hazard_ramp=91, hazard_sat=0.0194),
        Regime("chop",     0.000,  0.018,  0.012, turbulent=False,
               hazard_ramp=16, hazard_sat=0.1067),
        Regime("bear",     -0.0076, 0.030, 0.012, turbulent=True,
               hazard_ramp=38, hazard_sat=0.0459),
        Regime("crash",    -0.040,  0.060, 0.40, turbulent=True,
               hazard_ramp=3, hazard_sat=0.4861),
    ],
    # The diagonal is unused for aging regimes' timing (the hazard replaces it)
    # but still defines the exit DIRECTIONS via the off-diagonal renormalization,
    # so v1's matrix carries over verbatim.
    transition_matrix=DEFAULT_CONFIG.transition_matrix,
    jump_mu=DEFAULT_CONFIG.jump_mu,
    jump_sigma=DEFAULT_CONFIG.jump_sigma,
)
