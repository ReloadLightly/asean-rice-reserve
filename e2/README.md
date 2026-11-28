# Reading and reproducing E2

From the repository root with the E1 Python environment installed, run

```bash
bash e2/reproduce.sh artifacts/e2-reproduction
```

Use a fresh output directory. The command verifies E1 in a temporary copy, evaluates every modal trajectory using the original environment, fits the controls, runs the paired comparison, checks stochastic spot outcomes by complete enumeration, draws the decision figure, and audits the tables. It reads all ten checkpoints from `results/main`. Reproduction figures go under the output directory's `figures/` unless a second argument specifies a different path. All simulation and inference run locally on CPU.

Rerunning the same command rechecks E1 and resumes the sampling comparison. To resume only that stage, use `.venv310/bin/python -m e2.compare --output artifacts/e2-reproduction --resume`. The commands following this comparison in [the reproduction script](reproduce.sh) generate the exact spot check, figure and audit. The original plan fixes the distribution, comparisons, seeds, precision rule and decision probe. [Protocol](PROTOCOL.md)

| Observable | Where to find it |
|---|---|
| E1 shortage means, modal sequences and preserved verification certificate hash | [Replication](../results/e2/e1_replication.json) |
| All 208 cases, the physical variables and their rational probabilities | [Scenario support](../results/e2/support.csv) |
| Each E1 modal trajectory on the enumerated support and its outcome | [Modal trajectories](../results/e2/modal_support.csv) |
| How far probabilities vary on those modal paths within an identical mask | [Modal probability response](../results/e2/modal_probability_response.csv) |
| Three execution methods, by checkpoint, with MC error in their levels | [Checkpoint means](../results/e2/checkpoint_summary.csv) |
| Paired differences including national penalized loss, shortages and net costs | [Checkpoint contrasts](../results/e2/checkpoint_contrasts.csv) |
| Variation across five training seeds alongside MC error for the fixed policies | [Five-seed estimates](../results/e2/seed_summary.csv) |
| Probability shifts on paths reached by stochastic actors, by country and stage | [Total variation](../results/e2/information_use.csv) |
| Reference cell counts, evaluation occupancy and use of unseen masks | [Coverage](../results/e2/coverage.csv) and [fitted reference tables](../results/e2/controls) |
| Independent block estimates and scenario-conditional means | [Block metrics](../results/e2/block_metrics.csv) and [atom means](../results/e2/atom_means.npz) |
| Advance versus spot under each way of executing the actors | [Institutional contrasts](../results/e2/institution_contrasts.csv) |
| Exact stochastic spot outcomes from enumerating offers and acceptances | [Enumeration](../results/e2/exact_spot.csv) |
| Indonesia's feasible histories, action payoffs and control support | [Decision evidence](../results/e2/decision.json) and [distributions](../results/e2/decision.csv) |
| Precision looks, seeds, checkpoint fingerprints and artifact checks | [Run manifest](../results/e2/run_manifest.json) and [audit](../results/e2/audit.json) |

`atom_means.npz` includes axis labels for seed, treatment, execution method and metric. Its scenario axis follows `support.csv`. Indices 0–207 identify enumerated loss and forecast combinations. Use their supplied weights to obtain population means. Each sampling block estimates a fresh control. The estimand averages performance across fits of the declared size. An interval over blocks includes the variability of fitting a control and drawing actions. An interval over training seeds describes how the five independently trained policy triples differ.

Mask codes sum `2**action` for each legal action. Code 15 therefore permits actions 0, 1, 2 and 3. The modal response table prints action bits in increasing code order. In the coverage table, the phase-country fallback statistic repeats on each mask row for that checkpoint and execution method. Count it once per phase and country. Occupancies are probability-weighted; raw visit counts reflect the balanced number of action draws per atom.

Total variation is half the sum of absolute differences between two action distributions. For the modal response diagnostic, the reference distribution is the exact scenario-weighted mean over the same mask along modal paths. For stochastic execution it is the independently fitted reference table. The latter estimate includes finite reference error. A shift in probability can cost a country rice or improve its allocation. The paired welfare comparison measures which happened across the scenario population.
