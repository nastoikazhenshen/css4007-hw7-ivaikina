# HW7 submission — Blackjack

## AI-use declaration

I used ChatGPT for explanations, implementation assistance, checking calculations and editing the report. I wrote the notebook answers and ran the experiments locally.

## Setup and reproduction

Python 3.12.16, Gymnasium 1.2.3, NumPy 2.2.6 and Matplotlib 3.10.3. Environment: Blackjack-v1, natural=False, sab=False. Discount = 1.0; learning rate = 0.1.

Run from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python paper_replay.py
python experiments.py
```

The last command runs fixed-policy prediction, Q-learning training and frozen-policy evaluation. [Configuration](outputs/simulation/configuration.json).

## Part A — Count states and actions

- [Page 1 — Blackjack and introduction](screenshots/part-a/page-01.jpg)
- [Page 2 — Blackjack example and Durak](screenshots/part-a/page-02.jpg)
- [Page 3 — Durak and Tic-tac-toe](screenshots/part-a/page-03.jpg)
- [Page 4 — Nim](screenshots/part-a/page-04.jpg)
- [Page 5 — Comparison table](screenshots/part-a/page-05.jpg)

## Part B — Paper calculations

- [Page 1 — Initial data and histories](screenshots/part-b/page-01.jpg)
- [Page 2 — Model-based learning, sweep 1](screenshots/part-b/page-02.jpg)
- [Page 3 — Sweep 2 and Monte Carlo](screenshots/part-b/page-03.jpg)
- [Page 4 — Monte Carlo and TD(0), pass 1](screenshots/part-b/page-04.jpg)
- [Page 5 — TD(0), pass 2](screenshots/part-b/page-05.jpg)
- [Page 6 — TD(0) results and Q-learning formula](screenshots/part-b/page-06.jpg)
- [Page 7 — Q-learning, pass 1](screenshots/part-b/page-07.jpg)
- [Page 8 — Q-learning, pass 2](screenshots/part-b/page-08.jpg)
- [Page 9 — Final comparison](screenshots/part-b/page-09.jpg)

### Clarifications and corrections to the original paper work

- Blackjack: the 200 entries and 400 Q-values describe only observations with sums 12–21, not the entire simulator or terminal states. The hidden dealer card is not available to the learner. A usable ace can change from 11 to 1, reducing the risk of busting.
- Durak, [page 2](screenshots/part-a/page-02.jpg): 8♠ cannot defend against 10♣ when hearts are trumps. The legal options are A♣, 7♥, Q♥ and pick up (4 actions). Hand counts are not full-state counts because the opponent's hand and stock order may be hidden. Durak needs an especially large table; even the number of hands alone is large.
- Tic-tac-toe, [page 3](screenshots/part-a/page-03.jpg): the center cell is O, not X. There are two X and two O, so X moves next and the five legal placements remain unchanged. The 3^9 encodings include impossible symbol counts and boards that would require playing after a win.
- Nim: 60 pile configurations and 120 pile/turn encodings are counts for the stated representation, not a claim that every turn encoding is reachable. Action labels describe possible moves in general; only a subset is legal in any particular position.
- TD(0), [Part B page 5](screenshots/part-b/page-05.jpg), pass 2, game 4, step 2: the original successor value is written as -1. It should be V(END)=0; -1 is the reward. The target and final update -0.0181 are already correct. The original photos remain unchanged.
- The unobserved Part B pairs are (A, stick), (B, hit), (C, stick), (D, stick), (E, hit). The estimated transition probabilities come from four constructed histories and need not match actual game probabilities. The greedy actions from the final paper Q-table are stick at A, hit at B, and ties at C, D and E. This does not establish that the untried actions are good.

## Part C — Reproduce the calculations

The supplied histories in [paper-games.csv](data/paper-games.csv) and [states.csv](data/states.csv) were replayed in the original order. The model used two synchronous sweeps, Monte Carlo used one every-visit pass, and TD and Q-learning used two passes each.

[Full paper-versus-program comparison (247 entries)](outputs/paper-replay/paper_vs_program.csv) · [Final values](outputs/paper-replay/final_comparison.csv) · [All replay outputs](outputs/paper-replay/)

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Model-based | A | Sweep 2 | -0.333333 | -0.333333 | 0 | Matches |
| Model-based | B | Sweep 2 | 0 | 0 | 0 | Matches |
| MC | A | Final | -0.333333 | -0.333333 | 0 | Matches |
| MC | B | Final | 0 | 0 | 0 | Matches |
| TD(0) | A | Pass 2 final | -0.14003 | -0.14003 | 0 | Matches |
| TD(0) | B | Pass 2 final | -0.0181 | -0.0181 | 0 | Matches |
| TD(0) | B/stick | Pass 2, 4.2, successor | -1 | 0 | +1 | Terminal continuation is zero |
| Q-learning | A/hit | Pass 2 final | -0.13922 | -0.13922 | 0 | Matches |
| Q-learning | B/stick | Pass 2 final | -0.0181 | -0.0181 | 0 | Matches |

Values in this table are rounded for display; the CSV preserves full floating-point precision. 246 out of 247 comparisons agree within numerical precision. The remaining discrepancy is the notebook transcription error described above. All final values agree.

| State | Model-based | MC | TD(0) | Q(hit) | Q(stick) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | -0.333333 | -0.333333 | -0.14003 | -0.13922 | 0 |
| B | 0 | 0 | -0.0181 | 0 | -0.0181 |
| C | 0 | 0 | 0 | 0 | 0 |
| D | 0 | 0 | 0 | 0 | 0 |
| E | 0 | 0 | 0 | 0 | 0 |

Intermediate outputs: [learned model](outputs/paper-replay/model.csv), [sweeps](outputs/paper-replay/model_values.csv), [unobserved pairs](outputs/paper-replay/unobserved_pairs.csv), [MC returns](outputs/paper-replay/mc_returns.csv), [MC values](outputs/paper-replay/mc_values.csv), [TD updates](outputs/paper-replay/td_updates.csv), [TD values](outputs/paper-replay/td_values.csv), [Q updates](outputs/paper-replay/q_updates.csv), [Q values](outputs/paper-replay/q_values.csv).

The methods do not have to produce the same values after so little experience. Model-based evaluation uses empirical transition probabilities and rewards, MC averages full returns, TD updates incrementally and Q-learning maximizes over successor actions. Prescribed replay checks the update calculations but does not test exploration or action selection.

## Part D — Simulated games

### Fixed-policy value estimates

For each seed (11, 22, 33), I collected 10,000 games using the fixed policy (hit below 20, stick otherwise). The same saved transitions were used by model-based learning, MC and TD. The environment was seeded on its first reset only. Checkpoints: 100, 1,000 and 10,000 games.

| Seed | Shared log | 100 games | 1,000 games | 10,000 games |
| --- | --- | --- | --- | --- |
| 11 | [CSV](outputs/simulation/fixed/seed-11/games.csv) | [Tables](outputs/simulation/fixed/seed-11/games-100/) | [Tables](outputs/simulation/fixed/seed-11/games-1000/) | [Tables](outputs/simulation/fixed/seed-11/games-10000/) |
| 22 | [CSV](outputs/simulation/fixed/seed-22/games.csv) | [Tables](outputs/simulation/fixed/seed-22/games-100/) | [Tables](outputs/simulation/fixed/seed-22/games-1000/) | [Tables](outputs/simulation/fixed/seed-22/games-10000/) |
| 33 | [CSV](outputs/simulation/fixed/seed-33/games.csv) | [Tables](outputs/simulation/fixed/seed-33/games-100/) | [Tables](outputs/simulation/fixed/seed-33/games-1000/) | [Tables](outputs/simulation/fixed/seed-33/games-10000/) |

Every checkpoint contains separate usable-ace and no-usable-ace matrices for model-based, MC, TD and visit counts, the learned model, pair coverage and model convergence status. [Combined values](outputs/simulation/fixed_policy_comparison.csv) · [Examples](outputs/simulation/fixed_policy_examples.csv) · [Tracked states](outputs/simulation/fixed_policy_tracked_states.csv).

| Seed | Missing states at 100 / 1,000 / 10,000 | Model sweeps at 100 / 1,000 / 10,000 |
| --- | --- | --- |
| 11 | 264 / 117 / 80 | 6 / 12 / 11 |
| 22 | 244 / 115 / 80 | 6 / 10 / 11 |
| 33 | 242 / 113 / 80 | 5 / 11 / 11 |

All nine model evaluations converged (tolerance 1e-6, maximum 10,000 sweeps). No complete-game exclusions or states affected by missing successor information were reported. Unobserved pairs remain marked as unobserved. Missing estimates are NA rather than learned zero values. At the final checkpoint, the remaining 80 missing entries correspond to sums 4–11 with a usable ace; such combinations are not valid decision observations. The displayed simulation grid includes sums 4–21 and is broader than the restricted Part A table.

Examples from seed 11 (state format: player sum, dealer card, usable ace):

| State | Games | Visits | Model-based | MC | TD |
| --- | ---: | ---: | ---: | ---: | ---: |
| (20,10,no) | 100 | 6 | 0.333 | 0.333 | 0.173 |
| (20,10,no) | 1,000 | 60 | 0.467 | 0.467 | 0.511 |
| (20,10,no) | 10,000 | 606 | 0.416 | 0.416 | 0.439 |
| (19,10,no) | 100 | 7 | -0.295 | -0.286 | -0.279 |
| (19,10,no) | 1,000 | 61 | -0.665 | -0.689 | -0.775 |
| (19,10,no) | 10,000 | 447 | -0.729 | -0.736 | -0.723 |
| (4,6,no) | 100 | 0 | NA | NA | NA |
| (4,6,no) | 1,000 | 1 | -0.620 | -1.000 | 0.000 |
| (4,6,no) | 10,000 | 1 | -0.693 | -1.000 | 0.000 |
| (12,4,yes) | 100 | 0 | NA | NA | NA |
| (12,4,yes) | 1,000 | 0 | NA | NA | NA |
| (12,4,yes) | 10,000 | 1 | -0.666 | -1.000 | -0.074 |

Frequently visited states have more evidence and model-based/MC estimates often become closer. The rare state (4,6,no) still has just one sample after 10,000 games; MC remains -1, while the learned model changes using estimates of successor states and TD remains zero after its only update. The rare usable-ace state is also uncertain. TD with constant alpha can remain noisy: for seed 22, (20,10,no) has 633 visits with model/MC 0.417 and TD 0.094 at the last checkpoint. No exact reference value is available, so agreement is not proof of accuracy.

### Q-learning and baseline evaluation

Six independent Q-tables were trained (50,000 games per seed for epsilon 0.2 and epsilon 0). Exploration chooses uniformly between hit and stick. Greedy ties are broken randomly using a seeded action generator. Each frozen table and the baseline were evaluated for 10,000 new games with paired evaluation seeds, no updates and no exploration branch.

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 11 | Baseline | 1011 | 2962 | 6462 | 576 | 0 | -0.3500 |
| 11 | 0.2 | 1011 | 4260 | 4819 | 921 | 0 | -0.0559 |
| 11 | 0 | 1011 | 4102 | 4857 | 1041 | 0 | -0.0755 |
| 22 | Baseline | 1022 | 2935 | 6481 | 584 | 0 | -0.3546 |
| 22 | 0.2 | 1022 | 4209 | 4881 | 910 | 0 | -0.0672 |
| 22 | 0 | 1022 | 4120 | 4948 | 932 | 0 | -0.0828 |
| 33 | Baseline | 1033 | 2950 | 6496 | 554 | 0 | -0.3546 |
| 33 | 0.2 | 1033 | 4211 | 4945 | 844 | 0 | -0.0734 |
| 33 | 0 | 1033 | 4232 | 4846 | 922 | 0 | -0.0614 |

[Evaluation summary CSV](outputs/simulation/evaluation_summary.csv) · [All frozen evaluation logs](outputs/simulation/evaluation/).

Mean reward across seeds: baseline -0.35307; epsilon 0.2 -0.06550; epsilon 0 -0.07323. Both learned policies improve on the baseline for all three seeds. Epsilon 0.2 is better on seeds 11 and 22, but epsilon 0 is better on seed 33. The reward is still negative for all frozen evaluations, so improvement does not imply guaranteed winning or optimal play.

### Plots and learned policies

Training mean reward (not frozen evaluation):

| Seed | Epsilon 0.2 | Epsilon 0 |
| --- | ---: | ---: |
| 11 | -0.13974 | -0.08442 |
| 22 | -0.15318 | -0.08200 |
| 33 | -0.14730 | -0.07622 |

![Training reward, epsilon 0.2](outputs/simulation/plots/training-epsilon-0.2.png)

![Training reward, epsilon 0](outputs/simulation/plots/training-epsilon-0.png)

Each point represents 1,000 training games. Both plots show improvement from early blocks but substantial fluctuations. Training with epsilon 0 has a better mean training reward in all three runs because it does not deliberately take exploratory actions. After freezing the policies, epsilon 0.2 performs better on average. These two measures should not be confused.

| Seed | Epsilon 0.2 | Epsilon 0 |
| --- | --- | --- |
| 11 | [Q-values, visits, policy and logs](outputs/simulation/q-learning/epsilon-0.2/seed-11/) | [Q-values, visits, policy and logs](outputs/simulation/q-learning/epsilon-0/seed-11/) |
| 22 | [Q-values, visits, policy and logs](outputs/simulation/q-learning/epsilon-0.2/seed-22/) | [Q-values, visits, policy and logs](outputs/simulation/q-learning/epsilon-0/seed-22/) |
| 33 | [Q-values, visits, policy and logs](outputs/simulation/q-learning/epsilon-0.2/seed-33/) | [Q-values, visits, policy and logs](outputs/simulation/q-learning/epsilon-0/seed-33/) |

Each directory contains separate usable-ace and no-usable-ace Q-tables, hit/stick visit and Q matrices, greedy policy matrices, training games and learning curves. For example, at (20,6,no), seed 11 with epsilon 0.2 observed stick 433 times and hit 40 times. With epsilon 0, stick was observed 539 times and hit was never observed; its initial Q(hit)=0 is not evidence of its quality.

### Explain your results

- **Prediction vs. control:** model-based learning estimates transitions and rewards before evaluating a fixed policy. MC estimates V from complete returns; TD estimates V using immediate updates and successor values. Q-learning estimates action values and chooses actions using the highest Q-value.
- **Terminal transitions:** continuation is zero at END, so TD and Q-learning use only the observed final reward in their target. A cutoff is not a terminal reward or a complete MC return.
- **Usable aces:** the ace can change from 11 to 1, allowing the player to take another card with lower bust risk. Two hands with equal sums may therefore require different actions. The state and policy tables must distinguish them.
- **Exploration and coverage:** epsilon 0.2 deliberately tries both actions; epsilon 0 still breaks ties randomly but may fail to visit alternatives. Rare or unobserved states/actions make the estimates less reliable. Finite training and constant learning rate do not guarantee optimality.
- **Conclusion:** in my experiments both Q-learning variants improved on the baseline across all seeds. Exploration gave the better average frozen evaluation, but the result was not universal across seeds. More training and more seeds would help assess the reliability of the difference.

The action limit was 100. No cut-offs occurred in any of the 420,000 simulated games (30,000 fixed-policy, 300,000 training and 90,000 evaluation), so no games were excluded from the reported outcomes.
