# CW-ESN: Continuous-width echo state network

Research implementation accompanying *CW-ESN: Continuous-width echo state network for modeling chaotic dynamical systems* (Ruslan I. Abdulkadirov, Nabi Aydamirov, Robert Babayan, Adam Alikhanov and Pavel A. Lyakhov).

CW-ESN implements a continuous reservoir field, a spectral recurrent integral kernel and continuous readout weight functions. Numerical quadrature discretizes the field for computation.

## Quick start

Python 3.12 or 3.13 is recommended. In a terminal at the repository root:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows instead: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run.py check
```

The last command automatically unpacks the frozen files into an ignored local folder, verifies SHA-256 integrity, recomputes archived seed-level statistics, checks the Rössler sweep data and runs a small independent Lorenz-63 CW-ESN smoke test. It does **not** regenerate the predictions for all reported experiments.

| File(s) | Contents |
|---|---|
| `reservoirs.py`, `stable_ridge.py`, `systems.py` | Original model implementations, ridge solver, benchmark systems |
| `run.py` | Automatic preparation, checks and Rössler rerun |
| `benchmark_data.zip` | All ten original frozen training/validation datasets |
| `research.zip` | Original experiment scripts, configuration and selection locks, saved results, metrics, tuning records and audit evidence |
| `rossler_rollouts.part1`, `rossler_rollouts.part2` | Two byte ranges of the original compressed Rössler rollout NPZ; joined automatically and checked against its original SHA-256 |
| `requirements.txt`, `CITATION.cff`, `.gitignore` | Dependencies, citation metadata, exclusions |

Keep the inner archives and both rollout parts intact. No manual extraction of these files is required.

## Commands

- `python run.py prepare`: restore the archived experiment directory layout into `.cw_esn_work/`.
- `python run.py verify`: verify hashes, recompute stored metrics and independently check the saved Rössler rollout.
- `python run.py smoke`: train a small CW-ESN and autonomously forecast 100 steps; not a manuscript metric.
- `python run.py rossler`: rerun the validation-only Rössler ESN selection and dense evaluation, with outputs in a fresh local subdirectory. This is slower and does not replace the deposited numerical results.

## Results and provenance

After preparation, the protocol, reference trajectories and source implementations are under `.cw_esn_work/stage6/`. The main results are in `.cw_esn_work/expanded610/` (610 seed records, 14,640 short and 3,660 long test windows), including timing, ablation, statistical analysis, parameter sweeps and the selected hyperparameters. The phase-portrait illustrations use the earlier 190-instance cohort, not all 610 runs. Original experiment scripts and notes are in `cw_enhanced_export/`; original supporting evidence and earlier results are retained. The original, unchanged README and missing-artifact list are accessible after preparation.

For the Rössler ESN parameter sweep, the original configuration with ridge 1e-14 collapsed at all 201 values. A subsequent validation-only sensitivity check selected ridge 1e-12 from nine candidates on six validation parameters, retaining the original reservoir and data splits. The new sweep sustains oscillations at 199/201 values, with late collapses at c=6.12 and 6.24. Both original and retuned numerical results, the selection history, weights, retained trajectories, scripts and Figure 13 are preserved in the prepared workspace. The 610-instance fixed-parameter comparison is unchanged.

## Reproducibility status

This is a **partial reproducibility archive**, not a complete frozen end-to-end replay. Some originally saved prediction/reference arrays and fitted weights for the 190/610 cohorts and intermediate stages were not available in the transferred archives. See `.cw_esn_work/MISSING_ARTIFACTS.md` for the precise list. Original replay commands may require those files. The full paper figure collection is not duplicated here; only the original and corrected Figure 13 are included for the Rössler audit. No benchmark predictions or experimental values have been changed to produce this compact distribution.

## Citation and license

See `CITATION.cff`. The accompanying manuscript is prepared for submission to *Neural Networks*; no publication DOI has been assigned.

No license is assigned by this preparation package. Confirm that the authors and relevant rightsholders authorize public release and select an appropriate license before publishing.
