# ICA Refit and Verification Implementation Plan

> **For agentic workers:** Use test-driven-development for each component; root coordinates implementation and independent review.

**Goal:** Produce only independently saved, waveform-verified refitted ICA models for sub21.

**Architecture:** A focused refit module calls existing TFR reconstruction and verification functions; one editable-variable CLI provides preflight and fitting. No existing data or scientific processing definitions are replaced.

**Tech Stack:** Python3.12, MNE1.7.1, NumPy1.26.4, SciPy1.13.1; existing tfr_env only.

**Spec:** `2026-11-13-ica-refit-design.md` in this directory.

## Constraints and review focus

- Read inputs only; all model publication is after S1/S2 verification of every recording.
- Use saved exclusion IDs, explicit original settings, unchanged numeric tolerances.
- Refit remains a new fit; verify both memory result and actual serialized-model TFR reconstruction.
- Reject ambiguous/missing inputs, stale manifests, wrong channels/filter, invalid exclusions, changed inputs and existing outputs.
- Failed candidates are staged outside the TFR ICA discovery root.

## Tasks

- [x] Agent: write failing meaningful tests, implement `ica_refit.py` and `tests/test_ica_refit.py`; public `inspect_refit_inputs(subject,category,*,project_root,raw_root,audit_root,settings_path)` and `refit_subject(subject,category,*,project_root,raw_root,audit_root,settings_path,output_root,n_jobs=1)` return JSON-serializable reports. Raw/audit root may be None and follow defaults.
- [x] Root: add `0.0.refit_ica_and_verify.py` with editable defaults, `--check-inputs`, paths and resource arguments; test actual CLI dispatch and preflight.
- [x] Root: update README with minimal sync list, preflight, one sub21 Slurm job, success-only follow-up TFR check; document outputs and failure semantics.
- [x] Run full TFR suite, compile new files, review exported artifacts and fresh independent code review; fix material issues.
- [x] Record verification and report server commands, without claiming real sub21 fitting or submitting jobs.

Ruling: Work in isolated new filenames in the user's shared workspace, preserve their existing untracked changes, no commits or branch changes. The user's explicit route selection authorizes implementation; no additional approval round for this same workflow.
