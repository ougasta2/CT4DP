# CT4DP Project Agent Context

DTU 02807 (Computational Tools for Data Science) 5-member group project on DK1 day-ahead electricity price forecasting and large-error market regime diagnostics (`ougasta2/CT4DP`).

## Persistent Context Pointer
- For full chronological history, PR #1–#5 audit trail, model metrics, and remaining submission TODOs from prior Codex sessions (2026-10-31 to 2026-11-24), read `docs/CODEX_HISTORY_CONTEXT.md`. <!-- why: Keeps always-on context under Antigravity size/token budgets while preserving full cross-tool project memory -->
- Current active branch at handoff: `codex/report-overleaf-review` (latest commit `6238950`), with 4 locally modified Overleaf section files under `docs/report-overleaf/Sections/` (`00_abstract.tex`, `02_methods.tex`, `03_results.tex`, `04_discussion.tex`). <!-- why: Prevents accidental overwrite or loss of pending report edits -->

## Project Invariants
- Use `requirements-lock.txt` (`scikit-learn==1.7.2`) when reproducing or verifying team results. <!-- why: PR #3 showed sklearn 1.9.1 shifts HGB 2023 MAE (18.52 vs 18.39) and Apriori rule count (44 vs 46) -->
- Keep all primary benchmark comparisons strictly on the pre-auction 10:00 setup (48h/168h price lags); never mix in Energinet 18:00 forecasts or the separate 11:00 EXAA early-auction experiments (~40% ±5% hit rate). <!-- why: Prevents data-vintage leakage and recurring confusion between 10:00 benchmark and 11:00 exploratory runs -->
- Treat 2024 as exploratory chronological evaluation (not a blind holdout) and report uncertainty with 7-day block bootstrap intervals rather than i.i.d. daily bootstrap. <!-- why: 2024 was inspected during prior development, and daily loss differences have lag-1 autocorrelation (~0.19) that makes 1-day bootstrap overly narrow (PR #5 audit) -->
- Keep the 5-member IEEE Overleaf report within 12,500 characters excluding spaces (currently 12,314 chars; ~186 chars headroom) and preserve factual corrections (`MLP` uses `ReLU`, wind speed unit is `km/h`, RF selected `leaf=2` on 2022 MAE vs used `leaf=5`). <!-- why: Prevents accidental limit overrun or reintroducing previously caught draft errors -->
- Preserve the monorepo team layout (`team/a-lasso`, `team/b-random-forest`, `team/c-gradient-boosting`, `team/d-mlp`) and do not add third-party approval requirements to `main`; `ougasta2` merges via PR using Bypass rules (`Owner merges to main`). <!-- why: Thread 12/13 established monorepo structure and single-owner merge workflow after earlier repo-split and merge-block friction -->

## Key Commands
- Run unit tests: `.venv\Scripts\python.exe -m pytest`
- Run integrated team postprocessing: `.venv\Scripts\python.exe scripts/postprocess_team.py`
- Verify Overleaf source & submission packs: `docs/report-overleaf/` and `Report_Final/02807_submission_2026-11-24*`

## Boundaries
- Always:
  - Check `git status` and `docs/CODEX_HISTORY_CONTEXT.md` before modifying `docs/report-overleaf/` or `scripts/postprocess_team.py`. <!-- why: Avoids clobbering uncommitted submission edits or breaking reproducible appendix tables -->
- Ask first:
  - Creating/merging PRs into `main`, pushing to GitHub, modifying GitHub rulesets, or uploading/overwriting Overleaf packages. <!-- why: High-impact shared-team and grading-submission actions require explicit user approval -->
- Never:
  - Commit large per-hour prediction CSVs (`predictions.csv.gz`), restricted raw datasets (eSett/FRED), or trained model binaries to Git; keep them locally under `results/team/`. <!-- why: Enforces data redistribution constraints and keeps PR diffs clean (PR #2/#3/#4 convention) -->
