# CLAUDE.md

Read `summary.md` IN FULL before any work — it is the authoritative project state.

Hard rules (non-negotiable):
- §1: the generator + the closed-form answer key are the whole point. The
  answer-key self-test gate (`tests/test_answer_key.py`) must PASS before any
  code that calls an LLM runs.
- Determinism: same seed + config reproduces the same world.
- §11/§15: runs are self-serve — launched from the USER's terminal, checkpointed
  per forecast, resumable. Never reimplement that contract; extend it. Claude
  must not own long runs (recycled sessions kill them).
- The web dashboard (`webapp/`) is a visual layer: backend computes, frontend
  displays. No trading/execution features, ever.
