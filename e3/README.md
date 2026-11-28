# Reproducing the focal government experiment

From the root of this checkout with the E1 Python environment installed, run

```bash
bash e3/reproduce.sh artifacts/e3-reproduction
```

The command checks the archived E1/E2 inputs, trains five new seeds per focal country, settles every legal final purchase for evaluation, replays the matched season, draws the figure and independently audits the results. Repeating the command resumes training from the last saved update. The default reproduction directory is under `artifacts/`. All calculations run locally on CPU.

To inspect the matched season from the published policies, run

```bash
.venv310/bin/python -m e3.episode --output results/e3
```

The episode file contains the observations, choices, legal masks, contracts, deliveries, terminal stocks, national losses and shortages for each government in both executions. [Matched season](../results/e3/matched_season.json)

| File | What it measures |
|---|---|
| [Design](PROTOCOL.md) | Fixed partner assignments, scenario weights, training, and episode selection |
| [Training runs](../results/e3/training) | Full and mask-only policies in each checkpoint, optimizer and update state, chosen-reward history and source fingerprints |
| [Full evaluation](../results/e3/evaluation.csv) | One row per focal government, lineup, institution, distribution, shock regime and controller. Includes each partner’s shortage and the change from the archived focal actor |
| [Spillovers when the focal choice improves](../results/e3/spillovers.csv) | Shortage changes conditional on reducing focal expected national loss relative to the archived choice within the same observable cell. This supplementary breakdown pairs governments within a season before averaging |
| [Decision-level data](../results/e3/decisions.csv.gz) | Gzipped CSV with scenario weights, actions, attainable choices, decision costs and all national outcomes |
| [Conditional reference](../results/e3/observational_reference.csv) | Weighted national loss for each feasible action and every tied optimum, grouped by focal observation and mask |
| [Challenge availability](../results/e3/challenge_availability.csv) | Natural mass of covered and short states where a choice was possible |
| [Pooled results](../results/e3/pooled_results.csv) · [by training seed](../results/e3/pooled_by_seed.csv) | Equal-weight summaries of natural contexts or available balanced challenge cells. Conditional rates weight the relevant decision opportunities |
| [Shared-policy reference check](../results/e3/shared_reference.csv) | Cost of observing the same features and mask across four contexts without a lineup or treatment label |
| [Evaluation manifest](../results/e3/evaluation_manifest.json) · [Audit](../results/e3/audit.json) | Input and output hashes, continuation counts and independent population checks |

A lineup **02** assigns archive seed 0 to the first nonfocal country in Indonesia/Philippines/Thailand order and seed 2 to the second. The focal actor always uses seed 0 before the final decision. In `evaluation.csv`, filter on `regime=all` for the population estimate. Blank conditional rates mean the conditioning event had zero probability. The reference mixes equally over national-loss ties when computing outcomes for neighbors. Two nationally equivalent purchases can draw rice from different suppliers.

The learned full policy receives only the archived observation and legal actions. The comparator learns empirical means of sampled national rewards for each mask and action. Both have the same exposure to potential decisions, including forced passes. A mask/action with no sampled reward has initial value zero. During evaluation the learner acts greedily; for exactly equal values both controllers select the lowest legal action code.

The primary reference is computed separately for each specified lineup and treatment. Consequently its average can be optimistic for a shared policy that sees the same observation under different partners. As a supplementary audit, we pool identical observations across each four-context exposure class before minimizing and report the difference in attainable loss. This diagnostic uses only naturally occurring seasons and is computed after training.
