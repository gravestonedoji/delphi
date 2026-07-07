"""Delphi — synthetic calibration harness.

A regime-switching jump-diffusion world (the *generator*) with a closed-form
true probability of the next up-move (the *answer key*), used to grade an
LLM forecaster's calibration against ground truth that real markets can never
provide.

See SPEC / README for the full design. Delphi is a NEW project, not a fork of
Pythia; it reuses only three pure scoring primitives.
"""

__version__ = "0.0.1"
