# HW7 submission — Blackjack

## AI-use declaration

Which tools did you use, and for what?

## Setup and reproduction

Record dependency versions, installation steps and exact commands for the
paper replay, training and frozen-policy evaluation.

## Part A — Count states and actions

> Photo upload pending: the original JPEGs must be added at the paths below before the handwritten submission is complete.

- [Page 1 — Blackjack and introduction](screenshots/part-a/page-01.jpg)
- [Page 2 — Blackjack example and Durak](screenshots/part-a/page-02.jpg)
- [Page 3 — Durak and Tic-tac-toe](screenshots/part-a/page-03.jpg)
- [Page 4 — Nim](screenshots/part-a/page-04.jpg)
- [Page 5 — Comparison table](screenshots/part-a/page-05.jpg)

## Part B — Paper calculations

> Photo upload pending: the original JPEGs must be added at the paths below before the handwritten submission is complete.

- [Page 1 — Initial data and histories](screenshots/part-b/page-01.jpg)
- [Page 2 — Model-based learning, sweep 1](screenshots/part-b/page-02.jpg)
- [Page 3 — Sweep 2 and Monte Carlo](screenshots/part-b/page-03.jpg)
- [Page 4 — Monte Carlo and TD(0), pass 1](screenshots/part-b/page-04.jpg)
- [Page 5 — TD(0), pass 2](screenshots/part-b/page-05.jpg)
- [Page 6 — TD(0) results and Q-learning formula](screenshots/part-b/page-06.jpg)
- [Page 7 — Q-learning, pass 1](screenshots/part-b/page-07.jpg)
- [Page 8 — Q-learning, pass 2](screenshots/part-b/page-08.jpg)
- [Page 9 — Final comparison](screenshots/part-b/page-09.jpg)

Original photos must be committed before implementing learners. Keep originals alongside any corrections.

## Part C — Reproduce the calculations

Link the fixed-history replay output in outputs/paper-replay/.

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | --- | --- | --- | --- |

## Part D — Simulated games

### Fixed-policy value estimates

Link the shared logs, checkpoint value tables and visit counts. Explain
missing states and differences among model-based, Monte Carlo and TD estimates.

### Q-learning and baseline evaluation

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |

### Plots and learned policies

Link training curves, Q-tables, hit/stick policy tables and state-action counts.
Separate usable-ace and no-usable-ace results.

### Explain your results

Address prediction versus control, terminal updates, usable aces, exploration,
coverage, variation across seeds and whether the learned policy improved.
