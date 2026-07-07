# Delphi + Pythia — Canonical Project Summary

*This is the authoritative handoff document. It supersedes any earlier summary.
Last updated 2026-07-07. Two sibling projects:*
- **Delphi** (this repo) — the synthetic **wind tunnel**.
- **Pythia** (a private sibling repo) — the live real-ETF **test flight**.

---

## 1. The core idea

Delphi generates its own price series from a *known* random process, so it can
compute the **true probability that the next bar closes up (`p_true`)** in closed
form at every step, and grade an LLM forecaster against ground truth.

Real markets never reveal `p_true` (price moves once — a single coin flip), so a
forecast can only be graded against a noisy outcome. Delphi removes the noise and
measures `|p_forecast − p_true|` cleanly, every step. This is why it is NOT just a
faster backtester. Two non-negotiable components: **the generator** and **the
closed-form answer key** (validated by a 1,000,000-step self-test gate that must
pass before any LLM code runs).

**The relationship:** Delphi = wind tunnel (cheap/fast, truth-knowable, pre-qualify
candidates). Pythia = test flight (slow real-market forward test, the only evidence
that ultimately counts). Never spend a Pythia-week on something Delphi can reject
for $0.50.

---

## 2. The world (Delphi default — WEEKLY bars)

Regime-switching jump-diffusion. One bar = one week. Five hidden regimes; the
forecaster sees only the last 120 weeks of OHLCV + computed features.

| regime | weekly drift | weekly vol | jump rate | avg dwell | share | p_true |
|--------|-------------:|-----------:|----------:|----------:|------:|-------:|
| euphoria | +1.8% | 3.0% | 0.015 | ~7 wk | 3.5% | 0.69 |
| bull | +0.4% | 2.0% | 0.006 | ~81 wk (~1.5y) | 78.7% | 0.58 |
| chop | 0.0% | 1.8% | 0.012 | ~17 wk | 7.0% | 0.50 |
| bear | −0.76% | 3.0% | 0.012 | ~26 wk (~6mo) | 9.7% | 0.40 |
| crash | −4.0% | 6.0% | 0.40 | ~3 wk | 1.1% | 0.36 |

Global jumps: mean −5%, sd 11%, concentrated in crashes. Bull dominates (~79%,
"stairs up elevator down"); market compounds ~10.2%/yr; bear is 2022-shaped (slow
grind, not crashes); crash is COVID-shaped (short/violent/V-recovers). The
"insanity": from euphoria/bull the world can rug-pull straight to crash/bear with
a small KNOWN probability — insane to the forecaster, a known `T[i,k]` to us.
Everything in `delphi/config.py` (`DEFAULT_CONFIG`), reproducible from `seed`.

---

## 3. Components (Delphi)

- `config.py` — every dial; `generator.py` — the jump-diffusion path; `answer_key.py`
  — closed-form `p_true`; `scoring.py` — pure Brier primitives.
- `baselines.py` — coin_flip, drift (point-in-time), naive_momentum.
- `hmm.py` — **OracleFilter** (= Hamilton filter: true params, no regime knowledge,
  Bayes forward filter — the mathematical CEILING for any tape-reader) and
  **FittedHMM** (Baum-Welch EM, the "realistic quant").
- `features.py` — computed indicators injected into the prompt (trailing returns,
  realized vol, drawdown, streaks). Pure arithmetic over the same public window.
- `calibrate.py` — isotonic (PAV) calibration layer, no sklearn dep.
- `kelly.py` — Kelly betting report (calibration → compounded money).
- `forecaster.py` — blind windowed prompt → OpenRouter → JSON → graded Forecast.
  Timeout+retry, JSONL checkpoint, stratified sampling, lesson injection, a
  `regime_claim` output, and a `bayes_filter` baseline column on every run.
- `report.py` — gap-to-oracle headline, Brier ladder, calibration vs p_true,
  reliability curve, confidence-cap/tail, regime slice, regime-belief diagnostic
  (claimed vs true regime + detection lag).
- `reflect.py` — luck/skill decomposition (earned/lucky/unlucky/deserved) + LLM
  self-review → distilled lessons.
- `viz.py` — PNG of the hidden world (price + regime shading + jumps + p_true).
- `cli.py` — `selftest | generate | run | report | reflect | salvage | viz`.
- Orchestrators: `run_cycles.py` (lesson chains), `run_repeats.py` (averaged chains),
  `run_paired.py` (paired-seed A/B), `run_kelly.py`, `regrade_hmm.py`.
- `run_web.py` + `webapp/` + `delphi_web.bat` — the local web dashboard (§15).
- `prompts/market.txt` (v1, has features + regime_claim), `prompts/reflect.txt`;
  `prompts/library/` — named preprompts for web runs (`v1-default` = market.txt).
- `tests/test_answer_key.py` — the gate.

---

## 4. Model / cost

OpenRouter, model = config field. Cost only on forecaster + reflection calls;
everything else (generator, gate, HMM, report, viz, kelly) is local/free.
Standard wind-tunnel subject: `deepseek/deepseek-v4-flash` ($0.098/$0.197 per
M tok, ~$0.35 per 400-call run — 6× cheaper than V4 Pro), always passed
explicitly (runners / web composer / `cli run --model`). Note the code-level
fallback `DEFAULT_CONFIG.model` in `config.py` still reads
`deepseek/deepseek-v4-pro`, so a bare `cli run` with no `--model` uses V4 Pro.
Base URL is OpenRouter; can point at a local 5090 endpoint (Ollama/vLLM) with
a base-URL change.

---

## 5. THE central finding (graded against the answer key)

The LLM is a **confident overclaimer in a near-random world.** Re-grading all paid
forecasts via the HMM ceiling: **the LLM captured ~22% of the readable signal; a
free fitted statistical model captured ~56%**; the Bayes/Hamilton ceiling sits at
cal-err ~0.029 vs coin 0.078 (the residual is irreducible regime-uncertainty).
Brier-vs-realized HIDES this (model 0.255 vs coin 0.250 vs oracle 0.244); only the
answer-key comparison exposes a ~3× miscalibration. **That contrast is the entire
reason Delphi exists.**

**Kelly translation** (full-Kelly even-money bets, pooled over 1,350 forecasts):
raw LLM +0.0020 log/bet, isotonic-corrected +0.0055, Bayes +0.0112, oracle +0.0165,
coin 0. Worst single run: raw LLM compounded $1→$0.025 over 400 bets where the
oracle made $189; the isotonic fix (same forecasts, just de-confidenced) rescued it
24×. Overconfidence is invisible in Brier, lethal in compounding. Growth capture
(~18%/~50%) matches signal capture (~22%/~56%) — two independent methods agree.

---

## 6. Experiments (chronological)

- **3×400 lesson chain** (fresh seed/cycle): OSCILLATED — cycle 1's review said
  "trust the trend" → cycle 2 MORE overconfident (25%→41%) → corrected → cycle 3
  best. Non-monotonic. *Later shown to be confounded by path luck (see §8).*
- **3×50 stratified chain**: looked monotonic but cycle 1 was an unlucky-hard
  baseline; n=50 differences within noise (±0.011). Key real effect: a
  turbulent-enriched debrief produced humbler/better lessons from the start.
- **5×(3×50) repeats**: STOPPED at 2/15 cycles — n=50 chains can't rank anything
  (noise swamps effects; a sub-oracle Brier on 50 steps is guaranteed luck).
- **Preliminary unpaired math-vs-prose** (free, on saved data): math fix 0.0624 <
  prose lessons 0.0672; isotonic improved EVERY run incl. lessons runs (they stack)
  and never hurt.

---

## 7. The deferred / next items

- *(Done, see §12/§13/§14: multi-model showdown; reasoning-effort dial (null);
  synthetic anchoring test (it anchors — prior confirmed); semi-Markov aging
  world v2; Kalshi baseline column in Pythia.)*
- Skip Polymarket until the §9 news-reading phase. Contamination caveat: only
  live/post-cutoff odds count.

## 14. COMPLETED — world v2 (semi-Markov aging) + Pythia Kalshi column (2026-06-10)

**14.1 Delphi world v2 — `AGING_CONFIG` (`delphi/config.py`).** Opt-in semi-
Markov world: per-regime exit hazard h(a) = hazard_sat·min(a, M)/M rises with
regime age and SATURATES at age M — saturation is what keeps the expanded-state
(regime, age) Bayes filter EXACT, not approximate. hazard_sat was solved by
bisection so every regime's MEAN dwell matches v1 exactly (same shares, same
compounding, same exit directions incl. the euphoria→crash rug-pull; only the
dwell SHAPE changes). DEFAULT_CONFIG (v1) is untouched and the v1 generator
branch is verbatim — verified byte-identical by regenerating showdown seed
20000 and matching all 100 checkpointed p_true/regime/outcome values.
- Answer key: `p_true_for_state(i, age)` closed form; constant hazard reduces
  algebraically to the v1 formula (asserted in the gate).
- THE GATE extended (`tests/test_answer_key.py`, also `cli selftest` on any
  aging cfg): 1M-sim empirical vs closed form per (regime, age) at ages
  {1, M/2, M, M+10} — ALL PASS — plus mean-dwell calibration checks (≤2%).
- `OracleFilter` auto-expands to the exact (regime, age) filter on aging
  configs; brute-force enumeration on a toy world matches to 6 decimals; beats
  the misspecified geometric filter 7/10 seeds (mean L2 0.00262 vs 0.00267).
- Age visible in the key: fresh crash p_true 0.30 vs age-3 crash 0.41 (the
  V-recovery is now timeable); fresh euphoria 0.714 vs saturated 0.665.
- FINDING: the age signal adds only ~2% relative L2 to the perfect filter —
  v2 makes durations REALISTIC but barely harder for an HMM; experiments
  needing a big age edge should crank hazards (steeper, not mean-preserving).
- `Bar` gained `regime_age` ground truth. v1 experiments remain reproducible.

**14.2 Pythia — `kalshi` baseline column (`pythia/kalshi.py`).** Live since
this session: the 5th column on mapped tickers (SPY→^GSPC, QQQ→^NDX,
IBIT→BTC-USD), escalating the deploy gate to "beat the market".
- Read-only public Kalshi API (no account/key/orders; dollar-string quote
  fields). Whitelisted close-settling series only (hourly series excluded).
- Implied P(up) from the live book: above-strike ladder interpolation
  (monotone-forced mids) or range-bucket CDF (mass-normalized), mid-quotes
  with a spread gate; refuses to extrapolate outside quoted strikes.
- Settle-gap rule: contract must settle within 2 trading sessions of
  resolves_on; gap recorded per row. Sparse by design (currently ~Mon/Tue
  anchors match; Kalshi's weekly index series are dormant, dailies settle
  through Friday). NO backfill — live books only, logged before outcomes.
- Per the §13.3 anchoring result: odds are a COLUMN, never a prompt feature
  (rule documented in Pythia's CLAUDE.md + kalshi.py).
- 80 tests pass (20 new offline ladder/CDF/gap tests; one real sign bug in
  gap reporting caught by them). Live smoke: SPY claim resolving Friday read
  event KXINX-26JUN12H1600 (30 quoted markets) → implied P(up)=0.543; the
  5-session claim correctly skipped (nothing settles within tolerance).

**14.3 Pythia — the Delphi-validated correction stack, live (same session).**
The §8 recipe ported as measured arms on identical claims: `pythia` (raw
control, untouched), `pythia_coached` (lessons from `pythia reflect`, an
Opus self-review of the RESOLVED record; sha-audited), `pythia_iso` /
`pythia_coached_iso` (point-in-time PAV remaps fitted on each arm's own
resolved record; hard gate 150 resolved because Delphi measured isotonic
hurting below ~1,000 training points). 92 Pythia tests pass. First
`pythia reflect` deliberately left for the user to run (it switches the
coached arm on and doubles daily Opus calls). **Pythia now has its own
canonical `summary.md`** — Pythia state lives there from now on, not here.

---

## 8. COMPLETED — paired-seed race on V4 Flash (FINAL VERDICT)

Design: 10 fresh worlds, each forecast TWICE on identical steps (control vs
V4-Pro's distilled humility lessons), stratified sampling, ~1,923 paired
forecasts total (9 full seeds + seed 10900 paired on 123 matched steps after the
runner process was killed twice — see §11 for the cause; checkpoints made the
kills costless). Free arms added post-hoc: leave-one-seed-out isotonic on each
arm. Analysis: `race_verdict.py`; verdict logged in `runs/lessons_library.json`.

**FINAL (10/10 seeds each, weighted mean cal err vs p_true):**

| arm | cal err | helped in | mean Δ vs control | signal capture |
|---|---|---|---|---|
| control (raw Flash) | 0.0856 | — | — | **−2%** (worse than coin!) |
| lessons (prose) | 0.0683 | 10/10 | +0.0170 ± 0.0010 | 35% |
| math (LOSO isotonic) | 0.0637 | 10/10 | +0.0221 ± 0.0016 | 45% |
| **lessons + math** | **0.0608** | 10/10 | **+0.0248 ± 0.0009** | **51%** |
| (Bayes ceiling) | 0.0375 | | | 100% |

**The three answers to the project's central open question:**
1. **Lessons DO work** — 10/10 seeds, ~+0.017. The earlier "lessons oscillate /
   backfire" conclusion is dead: it was path-luck confounding in the unpaired
   chains. (Bonus: the lessons were written by V4 Pro, applied to Flash —
   self-coaching transfers across models.)
2. **But the free math fix works better** — beat lessons head-to-head in 8/10
   seeds (+0.022 vs +0.017), costs nothing, can't oscillate.
3. **They STACK** — lessons+math beat lessons alone in 10/10 and is best overall;
   the corrected LLM reaches ~51% signal capture, essentially matching the free
   fitted-HMM quant (~56%). Deployment recipe: coach the model AND calibrate its
   output; either alone leaves signal on the table.

Also notable: raw Flash control was at −2% capture (cal err 0.0856 vs coin's
0.0848 on these stratified steps) — an uncorrected LLM reads tape WORSE than
ignorance; all of its value is unlocked by correction layers.

---

## 9. Pythia (the live test flight) — current state (synced 2026-07-07)

**Pythia's own `summary.md` (private sibling repo) is canonical for Pythia
state; this is the cross-project sketch.** Autonomous daily self-grading
forecaster on 30 liquid ETFs (broad US, sector SPDRs, industries, intl,
bonds/credit, commodities, crypto). Live since 2026-06-01, Claude Opus as the
subject (since 2026-07-07 served through the user's Claude Code subscription
login — `+via:claude-code` stamped per row; ~$35/mo metered → $0 marginal),
5-day horizon, probabilities logged BEFORE outcomes, graded on real raw
closes via trading-calendar math. Hard compliance wall: NO autonomous
real-money execution ever (forecast + paper + grade only). 238 offline tests.

Ten forecaster columns on every claim — the Delphi-validated correction stack
(§8) runs as measured arms on identical claims:
- `pythia` (raw Opus, the permanent control), `pythia_coached` (distilled
  lessons, sha-audited), `pythia_macro` (point-in-time FRED macro, live
  2026-06-22 — the LLM's first plausible-edge test vs pure price models),
  `pythia_iso` / `pythia_coached_iso` (PAV remaps, auto-on at 150 resolved
  per Delphi's small-n isotonic finding), coin_flip / drift / naive_momentum,
  `hmm_filter` (the QUANT BAR — deploy gate #1), `kalshi` (the MARKET BAR,
  live order-book implied P(up) on mapped tickers — deploy gate #2).
- The §18 EM-truncation bug was audited + fixed on Pythia's side 2026-06-12
  (see §18), plus fit-health monitoring: every EM fit recorded and
  stability-checked against the previous fit; taints logged-never-dropped.
- Since 2026-07-07: a simulated-options paper book (P&L is where
  overconfidence becomes visible; entry-honesty gates, settle-at-intrinsic,
  read-time Kelly ladder — no broker, the wall stands), a high-conviction
  alert digest whose alert rule is itself logged and gradeable, and a
  local-only aggregates-only dashboard (`pythia publish`; going public is an
  open owner call).

**Roadmap (gated, not scheduled):** accumulate now (~30 graded claims per
trading day at maturity; record still far too small to rank — claims within a
day are correlated). First honest leaderboard read ~month 3 (≈ September
2026); month 3-6 the deploy-grade questions in order: beat `hmm_filter`? beat
`kalshi` on the matched subset?; month 6+ IF gates pass, manual small
human-placed positions only. Expectation set by Delphi: the first deployable
is likely the HMM, not the LLM — the LLM enters where a price model can't go:
reading the world (macro arm live; news-reading arm is next) — testable only
on post-cutoff data.

---

## 10. Known limitations

- Stateless calls → learning only at run boundary, not within a run.
- Geometric (memoryless) dwell times → durations exponentially spread (§7 fix).
- Global jump size (only frequency varies by regime) — per original spec.
- HMM's near-perfection in Delphi is home-field advantage (the world IS an HMM);
  on real markets it's a strong baseline, not a ceiling — confirmed by Pythia.
- Lit calibration ranks (Haiku best, Kimi worst) are from QA tasks, not price
  tapes — which is exactly why we run them through Delphi rather than trusting them.

---

## 11. Self-serve runners + dashboard (NEW — user runs these, not Claude)

**Why this exists:** long runs Claude launches as background tasks die when
Claude's session is interrupted/recycled (this — NOT machine sleep; the user is
on a desktop that never slept — killed the cycles run and the paired race twice).
Fix: runs are now launched from the USER's own terminal, independent of Claude.

- `run_showdown.py` + `showdown.bat` — multi-model showdown, **resumable**. Every
  forecast checkpoints to `runs/showdown_<model>_s<seed>.jsonl` immediately;
  rerunning the SAME command skips finished units and tops up partial ones (kill
  / reboot / rerun = nothing lost). All models forecast identical seeds+steps
  (fair paired comparison). `--validate` does 1 cheap call/model to verify ids.
  Writes `runs/showdown_status.json` + `runs/showdown_summary.json` (leaderboard:
  cal_err, overconf, signal-capture-vs-Bayes).
- `dashboard.py` + `dashboard.bat` — live view (3s refresh): per-unit progress
  bars, overall bar, RUNNING / STALLED / DEAD / DONE state (PID + file-activity),
  and a live leaderboard. Read-only; closing it changes nothing.
- `showdown_models.txt` — editable contender list (one OpenRouter id per line).
  forecaster.py gained `steps=` (explicit step list) + `checkpoint_append=` to
  support resume.

**Default showdown:** 5 models × 3 seeds × 100 steps ≈ 1,500 calls ≈ $4.

**Next-experiment runners (same contract: resumable, user-launched, dashboard
via `dashboard.bat --status runs\<tag>_status.json`, results in
`runs/<tag>_summary.json`; shared plumbing in `selfserve.py`):**
- `run_haiku_stack.py` + `haiku_stack.bat` — Haiku 4.5 control vs lessons
  (`runs/lessons2.txt`), paired on identical steps; LOSO-isotonic "math" arms
  computed free post-hoc → the §8 four-arm table on Haiku. 5 seeds × 2 × 100
  ≈ $10. Decides whether corrected Haiku beats corrected Flash (≈51%).
- `run_dial.py` + `dial.bat` — reasoning-effort dial (`none/low/high/xhigh`
  arms, same model/seeds/steps, OpenRouter `reasoning.effort` via new
  `Config.reasoning_effort`). Run `dial.bat --validate` first. Answers: does
  more thinking cause more overconfidence? Adds a "boldness" column.
- `run_anchor.py` + `anchor.bat` — synthetic prediction-market anchoring test
  (§7's mandatory pre-real-odds step). New `delphi/market.py`: consensus =
  out-of-sample FittedHMM filter + lag 2 + favorite-longshot shrink 0.85 +
  noise, injected as ONE neutral prompt line in the informed arm only; stored
  in every record as `baselines["consensus"]` (both arms). Verdict includes
  the anchoring-weight and crowd-wrong "echo test" diagnostics. ~$1.50.
- `forecaster.py` gained `user_extra_fn=` (per-step prompt block) and
  `extra_per_step=` (per-step stored baseline columns); answer-key gate
  re-passed after the changes.
- `run_web.py` + `webapp/` + `delphi_web.bat` (2026-06-11): web-composed runs,
  same contract, units = (model × preprompt × seed), spawned DETACHED from the
  server; `dashboard.py --status runs\<tag>_status.json` works on them and
  `showdown_models.txt` is shared by both interfaces. See §15.

## 12. COMPLETED — multi-model showdown (2026-06-10)

5 models × 3 seeds (20000/20100/20200) × 100 stratified steps, all models on
identical seeds+steps (paired). Llama-3.3-70b free tier rate-limited on ALL 300
calls → correctly excluded (drop it, or retry on the paid id). Results in
`runs/showdown_summary.json`:

| model | n | cal err | overconf | signal capture |
|---|---|---|---|---|
| **claude-haiku-4.5** | 300 | **0.0658** | 35% | **41%** |
| kimi-k2-0905 (neg. control) | 300 | 0.0741 | 52% | 23% |
| deepseek-v3.2 | 300 | 0.0790 | 41% | 13% |
| deepseek-v4-flash (incumbent) | 300 | 0.0834 | 59% | 3% |

Readings:
- **Haiku 4.5 wins decisively** — lit's "best-calibrated" rank reproduces on a
  price tape it has never seen. Raw Haiku (41%) lands near corrected Flash
  (lessons+math, 51%) with NO correction layers.
- **Instrument check passes**: Kimi shows the worst overconfidence profile next
  to Flash (52% overconf, mid-pack capture); raw Flash replicates its paired-race
  control result (~3% here vs −2% there) — the instrument is consistent across
  independent seed sets.
- LOSO isotonic on this data made every model WORSE — ~200 training points/fold
  is too few to fit the calibrator (the paired race used ~1,700). Don't run
  isotonic conclusions on n=300; raw numbers only.
- Open deployment question: does Haiku + lessons + math beat corrected Flash and
  approach the Bayes ceiling? (Haiku is ~10× Flash's price — only worth it if
  the corrected gap holds.) *Answered in §13.1.*

## 13. COMPLETED — three follow-up experiments (2026-06-10, self-serve runners)

**13.1 Haiku correction stack** (`runs/haiku_stack_summary.json`; 5 seeds ×
2 arms × 100 steps, seeds 30000–30400): raw Haiku 0.0697 cal err / 31% capture;
**+lessons 0.0610 / 50% capture, helped in 5/5 seeds** (mean Δ +0.0087 ± small —
about half the Flash effect, consistent with Haiku starting less broken). The
LOSO-isotonic arms came out WORSE than raw (math 5%, lessons+math 21% capture) —
the n≈400/fold overfit problem again, NOT evidence isotonic hurts; rerun with
`--steps 200` (resumes/extends) if an honest math arm is ever needed.
**Deployment verdict: Haiku+lessons (50%) ≈ corrected Flash (51%) at ~10× the
price → keep Flash as the wind-tunnel default; lessons transfer across models
(V4-Pro-written lessons coached Haiku too, 5/5).**

**13.2 Reasoning-effort dial** (`runs/dial_summary.json`; Flash, none/low/high/
xhigh × 3 seeds × 100 steps, seeds 35000–35200, 0 call errors): **NULL.** Paired
per-seed deltas vs `none`: low +0.0008, high −0.0036, xhigh +0.0017 — all inside
per-seed spread (±0.01), no monotonic boldness/overconfidence trend (xhigh was
actually the humblest: overconf 47% vs 58%, boldness 0.086 vs 0.097). No support
for "more reasoning → more overconfidence" at this n. Robust side-fact: raw
Flash sat at/below coin in ALL FOUR arms — the third independent replication.

**13.3 Synthetic-odds anchoring test** (`runs/anchor_summary.json`; Flash,
blind vs informed × 3 seeds × 100 steps, seeds 40000–40200, lag 2 / shrink 0.85 /
noise 0.03): **it anchors, decisively — the prior is confirmed.**
- Odds line "helped" in 3/3 seeds (blind −2% capture → informed 42%) — but the
  consensus ITSELF graded at 45%: **the informed LLM lands just BELOW the crowd
  it was shown; it subtracts value, adds none.**
- Anchoring weight: mean |forecast − consensus| halves (0.090 → 0.044).
- Echo test (92 crowd-wrong steps, consensus worse than coin): informed 0.0966
  vs blind 0.0906 — **it follows the crowd off the cliff.**
- Standing rule, now evidence-backed: real odds may serve as a BASELINE COLUMN
  (Pythia/Kalshi), never as a prompt feature expecting edge.

## 15. COMPLETED — local web dashboard over the self-serve machinery (2026-06-11)

`delphi_web.bat` → http://127.0.0.1:8400 (FastAPI backend `webapp/` + built
React/Vite/recharts frontend `webapp/web/`; first start pip-installs
fastapi/uvicorn and npm-builds once — needs Node installed). A VISUAL LAYER
ONLY: scoring/generation/answer key untouched, zero edits to `delphi/`; the
CLI, the .bats, and the terminal dashboard all keep working unchanged.

- **Runner:** `run_web.py --spec runs/web/<tag>_spec.json` — the §11 contract
  verbatim (per-forecast jsonl checkpoints, skip-finished/top-up-partial,
  status/summary json), with units = (model × preprompt × seed) and THE GATE
  run on EVERY launch including resumes (~3s; no LLM call if it fails — gate
  result recorded in status). The server spawns it DETACHED_PROCESS: verified
  the runner outlives a killed server; browser/server death loses nothing.
  Unit's status `model` field carries "model + prompt" so `dashboard.py
  --status runs\<tag>_status.json` renders web runs as-is.
- **Composer:** models = `showdown_models.txt` (read/write SHARED with the CLI,
  comments preserved; "Verify models" = the --validate 1-cheap-call check).
  Preprompts = `prompts/library/` + index.json, seeded from market.txt as
  builtin read-only `v1-default`; selected via `prompt_mode="library/<slug>"`
  (load_system_prompt resolves it — no forecaster change; deleted prompts keep
  their .txt so old runs still resume). Knobs: seeds/steps/stratify/window/
  path_length/workers/reasoning_effort + world v1/v2 selector (v2 flagged
  non-comparable; compare refuses to mix worlds). Pre-launch: exact call count
  (the runner's own step logic) + $ estimate from OpenRouter's public catalog
  (cached 24h; input tokens measured off a real rendered prompt, output assumed
  1200/call — ballpark by design).
- **Results (backend computes, frontend displays):** built from the jsonl
  checkpoints, never the summary files. Per-run + cross-run leaderboards with
  the ladder always pinned — coin/drift/momentum/bayes from the stored
  columns, FittedHMM trained once per world (regrade protocol, EM params
  cached `runs/web/cache/`); reliability curves w/ diagonal + p_true line;
  per-regime slices; paired compare (2+ arms, per-seed sign test when same
  run); plain-English explainer panels + verdicts GENERATED from the numbers
  (texts approved 2026-06-11; the §5 Brier-hides-it contrast is the screen's
  opening panel). Legacy runs (showdown/haiku_stack/dial/anchor) auto-
  discovered read-only; flashrace/cycles loose files deliberately excluded.
- **Tests:** `tests/test_webapp.py`, 18 offline tests (paired-steps/resume
  contract, library CRUD, metric math vs selfserve.metrics, API surface) incl.
  reproducing §12 (haiku 0.0658/41%) and §13.1 (lessons 5/5) from the real
  checkpoints; full suite 20 with the gate. Live smoke: all endpoints + a real
  3-call web run + one-click resume top-up + the detachment proof.

## 16. COMPLETED — dashboard hardening + redesign + failed-call surfacing (2026-06-12)

- **Env breakage fixed:** a machine-wide starlette upgrade (1.3.0) broke
  fastapi 0.115 at import (`Router.__init__() got ... 'on_startup'`) →
  fastapi 0.136.3. `delphi_web.bat` now health-checks
  `python -c "import webapp.server"` (catches version clashes, not just
  missing packages), self-repairs via pip, and shows the real error + fix
  command instead of vanishing. (Earlier .bat bug also fixed: a `)` inside an
  echo within a parenthesized block aborts cmd at PARSE time — window flashed
  closed before `pause`.)
- **UI redesign** (two research agents extracted live production CSS): Linear
  neutral scale/motion/white-alpha borders, Geist semantic triads + type ramp,
  Raycast top-edge highlights, sidebar shell; tables per Stripe/Grafana (36px
  rows, 11px uppercase headers, baseline rows badge-tagged
  BASELINE/QUANT/CEILING, best-arm values highlighted); charts on the
  Observable dark palette with gray reserved for baseline series. Composer
  links openrouter.ai/models. Server-offline banner + auto-reconnect — a tab
  that outlives the server no longer fails silently (that was the "blank
  composer" report). Monitor auto-selects the newest run.
- **Failed calls are now loud:** every run/unit reports its error-record count
  (exact line scan for `"error": "` — escaping makes it unambiguous); progress
  bars render failed calls as a RED segment (a 100%-failed run can no longer
  look like a green DONE; showdown's rate-limited llama unit now shows its
  300); run detail gets a cause box + **"Clear failed & retry"**
  (`POST /api/runs/<tag>/retry_failed`): rewrites checkpoints WITHOUT the
  error records — successful forecasts kept, no paid call repeated — then
  relaunches so the runner retries exactly those steps. Web runs only; refuses
  while the run is alive.
- Standing caveat, hit by the first real web run (nemotron `:free`, 300/300
  calls 404): OpenRouter `:free` ids need the account privacy setting to allow
  free endpoints (openrouter.ai/settings/privacy) — or use the paid id. The
  composer's "Verify models" catches this for one cheap call; use it.
- Tests 20 → 24 (error counting, checkpoint rewrite keeps good records, API
  guards). Verified live against the real failed run on a parallel server.

## 17. COMPLETED — FittedHMM fit-health check (2026-06-12)

Lightweight self-check on every Baum-Welch fit (`delphi/hmm.py`); zero change
to the EM math, OracleFilter, the answer key, scoring, or any default:
- `HMMParams` now records `converged` + `n_iter` alongside `loglik` (fields
  default so the webapp's cached params keep loading); `fit_hmm` flags whether
  the winning restart met the loglik tolerance before `iters` ran out.
- `fit_health(params)` → {ok, converged, n_iter, loglik, warnings}: flags
  non-convergence, non-finite params, and loose plausibility rails (per-bar
  |mu| > 0.20, sigma > 0.50, or sigma pinned at the floor — an order of
  magnitude outside anything a healthy weekly-return fit produces).
- `FittedHMM` carries `self.health` and warns LOUDLY (RuntimeWarning) at
  construction on a bad fit, so every consumer (regrade, market consensus,
  web training) inherits the warning for free. `build_report(...,
  fit_health=)` optionally stamps the same warnings into the report text +
  `summary["fit_health"]`; reports built the old way are byte-identical.
- New `tests/test_fit_health.py` — forces a non-converged fit (iters=2),
  asserts the construction warning and the report banner. Tests 24 → 25,
  gate included, all pass.
- FINDING, worth knowing: the default training fit (20k bars, `iters=100`)
  does NOT strictly converge — at the cutoff the loglik is still climbing
  ~2.6/iter; run to tolerance it converges at iteration 352, ~290 loglik
  higher. So fresh default trainings now warn, truthfully. Deliberately NOT
  "fixed" here: every historical FittedHMM baseline (the ~56% capture quant
  bar) was computed with this truncated fit, and raising `iters` would move
  the bar under all published numbers. If it's ever raised, re-run the
  `regrade_hmm.py` protocol before comparing capture %. *(Raised + regraded
  the same day — see §18.)*

## 18. COMPLETED — the converged quant bar: 56% was really 87% (2026-06-12)

Follow-through on §17's finding. Measured first, then fixed, then regraded —
`measure_em_convergence.py` (results in `runs/em_convergence_check.json`):
- Two quants trained on the SAME standard 20k training path (seed 1001217,
  the `FittedHMM.train` protocol), differing only in the iteration cap:
  iters=100 (the old default, converged=False at the cap) vs iters=600
  (converged=True at n_iter=352, loglik +276). Graded on 10 fresh 4000-bar
  default-world paths vs coin and the OracleFilter ceiling: **converged fit
  better 10/10 seeds, capture 58.7% → 86.0%** (cal err 0.0492 → 0.0351
  against a 0.0279 ceiling — half the truncated quant's remaining gap was
  the truncation). The param story: the truncated fit stalls with two
  near-duplicate low-vol states; the extra ~250 iterations separate the five
  regimes cleanly (deeper/fatter crash state, distinct chop/bear/bull vols).
- **THE FIX:** `fit_hmm` default `iters` 100 → 1000 (`delphi/hmm.py`). It is
  a safety cap, not a budget — the loop already breaks at the loglik
  tolerance (~352 on the standard path; ~2.7 min one-time, was ~45s), and a
  fit that still hits the cap warns via the §17 health check. Determinism
  untouched (same seed → same fit, just run to completion).
- **Regrade protocol re-run over all 1,350 paid forecasts** (`regrade_hmm.py`):
  LLM capture 22% (unchanged — stored forecasts), **fitted quant 56% → 87%**
  (per-file 85–90%). THIS SUPERSEDES the §5 quant bar and kills §8's "the
  corrected LLM (~51%) essentially matches the free quant" framing: the
  honest gap is 51% vs 87%. The §5 core contrast gets STARKER — the free
  fitted model now captures ~4× what the LLM reads from the same tape.
  Strengthens §9's "the first deployable is likely the HMM, not the LLM".
- Webapp quant retrained: `runs/web/cache/fitted_hmm_v1.json` rebuilt from
  the converged fit (old params kept as `.stale-100iters.bak`); the cache
  now persists `converged`/`n_iter` (`webapp/results.py`), so §17 fit health
  survives the disk round-trip. Dashboards now show the honest (higher)
  quant bar; `market.py`'s consensus and any future training converge
  automatically. Historical caveats: §13.3's anchoring consensus and the v2
  filter-comparison numbers in §14.1 were built on truncated fits — verdicts
  directionally safe (anchoring is about the LLM following ANY crowd), but
  don't reuse their absolute capture numbers.
- Tests 25/25 incl. the gate, run against the retrained cache. Pythia's
  `hmm_baseline.py` is separate code — checked for the same truncation bug
  on Pythia's side the same day (its summary §10): 28/30 watchlist fits WERE
  truncated at iters=40, but the case was mild — bar values barely moved
  (max |ΔP(up)| 0.028, 0/30 ≥ 0.05) — its EM cap is now 1000, changeover
  stamped per row, nothing logged rewritten.
