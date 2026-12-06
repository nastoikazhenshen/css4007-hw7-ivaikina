# HW7 — local PyCharm workflow

Use Python 3.11 or 3.12. Extract the archive into the root of the cloned repository (the folder containing README.md and data/). It does not replace README.md, SUBMISSION.md, data/, or the original photos.

Before adding learning code, confirm the original notebook photographs have been committed as required by the assignment. Keep them unchanged; PAPER_CORRECTIONS.md records corrections separately.

## Setup

In the PyCharm terminal, with the project's virtual environment active:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Part C — fixed histories

```sh
python paper_replay.py
```

The script reads the original starter CSVs, prints the full calculations, and writes `outputs/paper-replay/`: transition counts/probabilities/rewards, unobserved pairs, two synchronous sweeps, Monte Carlo returns and counts, all 16 TD and all 16 Q updates, final tables, and `paper_vs_program.csv`. The difference is program minus paper; tiny floating-point differences within 1e-12 are treated as matches. A handwritten TD successor-value typo is preserved in the comparison; the final values match.

## Part D — real Gymnasium experiments

Optional smoke test (not for submission):

```sh
python experiments.py --quick
```

Run the full assignment:

```sh
python experiments.py
```

Output is under `outputs/simulation/`. The full run collects 30,000 fixed-policy games, trains 300,000 Q-learning games, and evaluates 90,000 new games. Three seeds, two epsilon settings, and paired baseline evaluation are used. No API key or GPU required.

The simulation saves:
- `configuration.json`: Python and dependency versions, parameters and safety-limit handling.
- `fixed/seed-*/games.csv`: shared fixed-policy game logs; three checkpoints in `games-100/`, `games-1000/`, `games-10000/` with model estimates, visits, coverage, MC and TD tables, and convergence status.
- `fixed_policy_comparison.csv`, `fixed_policy_examples.csv`, `fixed_policy_tracked_states.csv`: evidence for comparison of frequent/rare states and their changes across checkpoints.
- `q-learning/epsilon-*/seed-*/`: training logs, reward curves, summary, Q-values, visits and greedy policies split by ace flag.
- `evaluation/`: frozen-policy and baseline evaluation logs, per-policy summaries.
- `evaluation_summary.csv`: all nine evaluation runs.
- `plots/`: two training-only reward plots.

The observation grid includes player totals 4–21; impossible or unvisited combinations are not reported as observed estimates. Prediction tables use NA for missing estimates. Q-table zeros remain initialization when counts are zero. Both normalized END and the raw environment successor observation are logged. Cut-offs are flagged, reported in counts and excluded from outcome means; incomplete fixed-policy games are excluded from all three prediction methods. Q-learning keeps valid online updates with nonterminal continuation, even if the episode is later cut off. If any occur, inspect the cut-off rows and report the reason.

## What to share for your own analysis

Send `outputs/paper-replay/paper_vs_program.csv`, `outputs/simulation/evaluation_summary.csv`, `outputs/simulation/fixed_policy_tracked_states.csv`, the model_status.json files (or all outputs as a ZIP), and both training plots. Explain results in your own words in SUBMISSION.md; declare AI assistance according to course guidance. Record the commands above and the actual dependency versions from configuration.json.

Do not commit smoke-test results. If created, delete `outputs/smoke-test/` before committing. Commit only after inspecting the real outputs.
