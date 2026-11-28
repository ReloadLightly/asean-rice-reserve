# Can governments insure one another with rice promises?

**ASEAN Rice Reserve · E1 · Working paper and executable research artifact**

## Abstract

When national governments control rice stocks and face uncertain harvests, does allowing voluntary, binding supply commitments before a crisis reduce shortages relative to negotiating only afterwards? We train three independent national PPO policies in a conserved-inventory PettingZoo game, comparing spot trading with the same spot market plus advance contracts. Five paired training seeds each receive 51,200 seasons per treatment; final policies face the same 1,024 held-out shock paths. Advance access increases mean regional unmet demand from **10.641 to 11.541 kt** (paired difference +0.899; 95% seed-t interval -0.324 to 2.122). Four seed pairs worsen and one ties. Every final deterministic policy triple follows a fixed action sequence across the held-out panel: adaptive risk sharing was not learned at this budget. A validation-tuned threshold rule performs substantially better than either learned treatment. The result concerns a synthetic reserve-scale economy with fixed prices and perfect enforcement; it is not an estimated effect of APTERR in practice.

## 1. Motivation and institutional grounding

Mujahid and Kornher pool supply assuming rice can flow freely between countries. Their roughly **44% reduction is in required buffer stocks**, under historical supply data and a specified consumption-stability criterion—not the shortage effect of advance contracts. This motivates our question: can autonomous governments realize pooling benefits when every shipment needs an explicit agreement and each government cares about its own population? We do not tune toward 44%. [Chapter, §17.4.1 and Table 17.5](https://doi.org/10.1007/978-3-319-28201-5_17).

[APTERR's programme rules](https://apterr.org/how-we-work/apterr-programmes) distinguish advance bilateral arrangements under Tier 1 from on-the-spot agreements under Tier 2. The linked [Japan–Philippines report](https://www.apterr.org/meeting/87-11-october-2018) documents the first Tier 1 memorandum's signing in October 2018; it does not publish the signed agreement's full terms. Our unconditional settlement, fixed price and timing are experimental assumptions. Actual APTERR terms include negotiated specifications, payment and delivery; Tier 1 refers to prevailing international prices.

The [2011 Agreement, Attachment 1](https://bo.dsaj.gov.mo/bo/ii/2013/34/aviso29.asp) lists Indonesia, Philippines and Thailand earmarks of 12,000, 12,000 and 15,000 metric tonnes. We assume those quantities are physically available and use them as synthetic opening stocks. They are **earmarks, not measured national inventories**. All harvests, demands, forecasts, shock probabilities, incentives and transport quantities below are chosen. [Source audit](docs/sources.md) · [Machine-readable country inputs](data/country_inputs.json).

## 2. Model: a season in four decisions

One kt is 1,000 metric tonnes of rice. There is no paddy conversion or currency calibration.

| Quantity | Indonesia | Philippines | Thailand |
|---|---:|---:|---:|
| Opening stock, kt; scale from sourced earmarks | 12 | 12 | 15 |
| Synthetic normal harvest, kt | 12 | 12 | 12 |
| Synthetic demand, kt | 22 | 23 | 24 |

Each training season draws either a localized shock affecting one country or a correlated shock affecting two/three countries, with equal regime probabilities. Affected sets are uniform; each affected country loses 6 or 10 kt with equal probability. Every government privately receives a binary warning, correct with probability .75. The regime and losses remain hidden until harvest. Fixed inputs, stocks and signed obligations are public.

1. **Advance offer, time 0:** choose no offer, or a partner and 2/4 kt. Only unreserved rice already in storage can back a promise. A proposal alone reserves nothing.
2. **Advance acceptance, time 0:** accept any feasible subset of incoming offers, including none. Acceptance locks the seller's rice and transport capacity. Agents see only offers addressed to them; accepted obligations become public. In `spot`, these first two stages are forced passes.
3. **Harvest and spot offer, time 1:** harvest arrives and losses become public. Both treatments can offer 2/4 kt to a chosen partner or decline. Earlier promises remain binding.
4. **Spot acceptance, time 1:** recipients freely choose a feasible subset. Both kinds of contract dispatch at time 2, arrive at time 3, and serve domestic demand at time 4.

Seasonal capacities are 6 kt outbound and 8 kt inbound per country. Incoming rice cannot back a simultaneous outgoing shipment. A tonne cannot be promised twice. Prices, freight, capacity, information and delivery times are identical across treatments. **There is no artificial spot delay, advance discount or reward for cooperation.** Extra pre-crisis negotiation is the institutional change; it also supplies an extra bilateral contact opportunity.

At a common price of 1 cost unit/kt, with buyer-paid freight .1/kt,

```
national net cost = purchases + freight - sale receipts
national loss     = 10 × unmet demand + national net cost
national reward   = -national loss
regional loss     = 10 × regional unmet demand + total freight
```

Internal payments cancel regionally. Purchases, receipts and freight remain separate in the saved data. Costs are synthetic units; negative national net costs mean net receipts. Initial procurement and production costs are omitted, as are credit constraints, carryover and terminal stock value. Binding exports can worsen a seller's domestic shortage after a bad harvest. The [full model](docs/model.md) gives observation features, action codes, conservation identities and timing.

## 3. Verification before interpretation

**38 tests pass.** They check stock conservation, competing claims on one exporter, binding settlement, equal arrival times, hidden-harvest and private-forecast leakage, deterministic replay, the PettingZoo parallel API, planner feasibility, PPO parameter changes, and exact checkpoint continuation. Full evaluation uses event-level inventory and payment assertions. A faster training mode follows the same transitions; checked and unchecked outputs agree exactly.

A two-country decision can be solved backwards by hand. Seller A has 4 kt, buyer B has zero, both demand 2, and neither harvests anything. A's fixed policy offers B 2 kt. At B's final decision, declining loses `10 × 2 = 20`; accepting loses `2 × (1 + .1) = 2.2`. Accepting is optimal. Both then consume 2 kt, A receives 2, and regional freight is .2. The implementation enumerates legal responses and checks these accounts. A second fixture makes an uncertain exporter optimally decline: expected losses are 0, 8 and 16 for promising 0, 2 and 4 kt. [Tests](tests/test_env.py) · [Worked derivation](docs/model.md#backward-induction-against-a-fixed-partner).

The small engineering pass ran first: 8 updates × 32 seasons per treatment, followed by 16 validation and 16 evaluation scenarios per shock regime. Its results are a pipeline check, not scientific evidence. [Verified engineering artifacts](results/engineering_final/verification.json).

## 4. Experiment and learning

We use [clipped PPO](https://arxiv.org/abs/1707.06347) with masked categorical actions: the finite partner/quantity and acceptance choices fit a small discrete policy. Each country owns separate 64×64 tanh actor and critic networks. Neither network consumes other countries' private observations, rewards or gradients. The public ledger is shared information, not centralized control.

Each update uses 128 complete four-stage seasons and four full-batch gradient epochs, learning rate .0003, clipping .2, entropy coefficient .02, value coefficient .5, gradient norm .5, and discount/GAE parameters both 1. National rewards are divided by 100 for optimization. There is no regional training reward. Final checkpoints are used without selecting on validation or test performance. Evaluation uses deterministic masked argmax; training curves describe stochastic actions.

Five independent paired seeds, 0–4, train 400 updates each in each treatment: **512,000 training seasons**, 2,048,000 parallel decision transitions. Validation uses 128 scenarios per regime; final evaluation uses 512 per regime. Seeds occupy disjoint namespaces, with identical held-out paths across treatments, training seeds and baselines. Finite scenario support means held-out draws can repeat a physical state seen during training. [Protocol and exact seed rules](docs/protocol.md) · [Run manifest](results/main/manifest.json).

Comparators use the same stocks and shocks:

- **National self-insurance:** never trade; no extra reserves or optimized stock budget.
- **Reserve-threshold rule:** choose partners and quantities from observable projected surpluses; accept only individually worthwhile offers. Tune the reserve threshold separately per treatment over {−4, −2, 0, 2, 4} kt on validation loss only. Validation selects −2 kt in both treatments. This rule is tuned for regional loss; its offers need not be individually optimal.
- **Regional planner:** observe realized harvests at spot time and exactly minimize regional loss in 2 kt lots under the same inventory, total transport and arrival constraints. It removes consent and bilateral message limits. This is an optimistic physical benchmark, not an attainable bargaining equilibrium or a clairvoyant pre-crisis policy.

[Baseline definitions](docs/baselines.md) · [Validation scores](results/main/tuning.csv).

## 5. Held-out results

**Advance commitments did not improve these learned policies.** Mean regional unmet demand rises by 0.899 kt (899 tonnes) per season. The five paired effects are +2.402, 0.000, +1.207, +0.832 and +0.055 kt. The seed-t interval is [−0.324, +2.122]; the paired two-way bootstrap interval is [+0.187, +1.724]. The intervals disagree about zero, illustrating sensitivity to uncertainty estimation with five seeds. We do not claim an established general harmful effect.

The increase is +1.201 kt under localized shocks and +0.598 kt under correlated shocks. Neither PPO treatment beats national self-insurance on mean shortage. The threshold rule and planner expose substantial room for better allocation, especially under localized shocks.

| Policy | Localized unmet | Correlated unmet | Overall unmet | Overall regional loss |
|---|---:|---:|---:|---:|
| National self-insurance | 6.031 | 15.141 | 10.586 | 105.859 |
| Threshold · spot | 2.984 | 14.086 | 8.535 | 85.737 |
| Threshold · advance | 2.908 | 14.086 | 8.497 | 85.415 |
| PPO · spot | 6.145 | 15.138 | 10.641 | 106.614 |
| PPO · advance | 7.346 | 15.736 | 11.541 | 115.806 |
| Regional planner | 2.518 | 14.086 | 8.302 | 83.306 |

*Mean unmet demand in kt per season. PPO averages five independently trained triples; each sees the identical 1,024-scenario panel. The two shock regimes receive equal weight.*

![Held-out shortages and paired treatment differences](figures/outcomes.svg)

**Figure 1.** Shock-regime means and advance-minus-spot PPO differences. Dots are individual training-seed effects. Thick bars are 95% Student-t intervals across five seed means, conditional on the fixed panel; thin bars are a paired two-way bootstrap resampling seeds and common scenario indices within each shock regime. These are descriptive intervals from a small-seed experiment, not claims of external policy validity. [PNG](figures/outcomes.png) · [PDF](figures/outcomes.pdf).

| Country | Unmet: spot / advance (kt) | Net cost: spot / advance | Paired loss change [95% seed-t interval] |
|---|---:|---:|---:|
| Indonesia | 3.066 / 2.996 | 0.880 / 1.840 | +0.257 [-21.323, +21.836] |
| Philippines | 4.320 / 5.202 | 0.080 / -0.720 | +8.020 [-15.764, +31.804] |
| Thailand | 3.255 / 3.342 | -0.760 / -0.720 | +0.915 [-9.231, +11.061] |

*Positive differences mean advance made the country worse off on that measure. Net trading cost excludes the shortage penalty; loss includes it. Cost and loss use synthetic cost units.*

Mean national loss increases for all three countries, although every country’s seed-t interval includes zero. Indonesia’s slightly lower unmet demand is offset by higher net purchase costs. The Philippines bears most of the average shortage increase (+0.882 kt), while seed-specific gains and losses vary sharply. Across matched seed–scenario pairs, national loss is higher under advance in 42.3% of Indonesian, 60.0% of Philippine and 48.8% of Thai outcomes; these are descriptive frequencies, not independent-replication counts. The raw rows also retain purchases, freight and sale receipts separately.

[All 14,336 raw evaluation rows](results/main/evaluation.csv) · [All paired seed differences](results/main/paired_differences.csv) · [Means and uncertainty](results/main/summary.json) · [Promise networks and paired harms](results/main/behavior.json).

![Training trajectories](figures/training.svg)

**Figure 2.** Each independent run, with faint raw batches and trailing 15-update averages. These stochastic training curves neither establish convergence nor replace held-out evaluation. [PNG](figures/training.png) · [PDF](figures/training.pdf).

## 6. What the policies did

**The trained policies failed to use the available information adaptively.** For each of the ten final policy triples, all 1,024 held-out scenarios produce exactly one deterministic 12-action sequence. This statement concerns masked-argmax actions on this panel, not identical neural probabilities in every possible state. Seeds 1 and 4 decline all advance agreements; seeds 0, 2 and 3 repeatedly make fixed commitments. Consequently 60% of pooled seed–scenario episodes contain a promise, but within each seed promise use is all-or-none. All signed quantities are delivered, as required by the institution.

Mean PPO flows below average all five seeds and both shock regimes; rows with zero flows throughout are omitted. The right column includes both advance and spot shipments. More shipping is not evidence of better insurance.

| Seller → buyer | Spot-only deliveries (kt) | Advance promises (kt) | Advance-treatment deliveries (kt) |
|---|---:|---:|---:|
| Indonesia → Philippines | 0.000 | 0.400 | 0.800 |
| Philippines → Indonesia | 0.400 | 0.400 | 0.800 |
| Philippines → Thailand | 0.400 | 0.400 | 0.800 |
| Thailand → Indonesia | 0.400 | 0.800 | 1.600 |
| Thailand → Philippines | 0.800 | 0.000 | 0.000 |

For the illustration, fix training seed 0 and choose the held-out episode closest to the median absolute treatment difference among its episodes with a promise, breaking ties by scenario seed. This selects **scenario 2000000003**, with a 6 kt Indonesian harvest loss and no loss elsewhere. The rule was specified before final evaluation; it conditions on a promise and does not select a representative population effect.

In the advance treatment, the Philippines and Thailand each promise Indonesia 2 kt. Indonesia then has 18 kt of own supply plus 4 kt already promised, exactly covering its 22 kt demand. Nevertheless its learned policy accepts another 2 kt spot offer from each partner. It ends with **4 kt unused**, while the Philippines is short 3 kt and Thailand 1 kt. Spot-only trading ships 2 kt from each partner and leaves just 1 kt of regional shortage. National losses in country order are [4.4, 8.0, −2.0] under spot and [8.8, 26.0, 6.0] under advance.

One decision matters: declining Indonesia’s two additional spot offers, holding every other recorded action fixed, restores the spot outcome—1 kt shortage and regional loss 10.4 rather than 40.8. This [checked diagnostic](results/main/decision_check.json) illustrates redundant purchasing and failure to account for existing promises. It does not show a clever response to the warning: this policy takes the same actions elsewhere. Reproduce the diagnostic with `.venv310/bin/python examples/check_decision.py --results results/main`.

![Matched season: commitments, shocks and deliveries](figures/episode.svg)

**Figure 3.** The same held-out shock path under both saved policy triples. Three frames show signed commitments, harvest losses and delivered rice. The illustration is selected for explanation, not used to estimate the average effect. [Complete observations, decisions and inventory trace](results/main/episode.json) · [PNG](figures/episode.png) · [PDF](figures/episode.pdf).

Replay it locally, with no retraining or API calls:

```bash
.venv310/bin/python -m rice_reserve replay --results results/main
```

## 7. Interpretation and limits

The substantive negative finding is a failure of decentralized learning in this setting. Permission to commit creates more trades and sometimes redundant obligations, without producing adaptive insurance at the chosen training budget. The aggregate comparison cannot separate a poor learned policy from a poor institution. The much better threshold benchmark shows that physical scarcity alone does not explain the PPO results; the planner’s remaining shortages show that trading cannot remove every correlated-shock deficit.

The fixed price matters. After a favorable warning, the synthetic probability of being hit is 7/22. For an Indonesian or Thai exporter promising 2 kt without offsetting imports or later replacement, the expected extra shortage penalty is `10 × 2 × 7/22 = 6.36`, against receipts of 2. A spot export from a known surplus can avoid that risk. Higher negotiated prices, contingent quantities, stronger forecasts or repeated relationships could change the incentives; none is tested here.

This first study does not establish a Nash equilibrium or PPO convergence. It tests a fixed training budget, one reward/price regime, one forecast quality and one capacity setting. The institutional contrast includes the extra advance bargaining opportunity. Five training seeds give limited precision; policies are evaluated within the same synthetic distribution, without cross-seed partner matching. Enforcement is perfect, stocks are assumed available, harvests become public, and each season ends without a value for retained rice. The planner relaxes consent and message limits. Country names identify the earmark source, not empirical estimates of national behavior. These limits constrain the result rather than making a negative result uninformative.

## 8. Reproduce and inspect

Python 3.10.12 was used in the WSL checkout. The implementation uses CPU PyTorch only; this Codex-assisted workflow requires no paid model APIs, model credentials or hosted compute. Dependencies are pinned in [pyproject.toml](pyproject.toml), and executed versions and source hashes are in the manifest. Install a CPU wheel in a fresh environment:

```bash
python3.10 -m venv .venv310
.venv310/bin/python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.venv310/bin/python -m pip install -e '.[dev]'
.venv310/bin/python -m pytest -q
```

Reproduce the full training and evaluation in a new directory (saved published results remain available):

```bash
.venv310/bin/python -u -m rice_reserve train --output artifacts/reproduction --seeds 0 1 2 3 4 --updates 400 --batch-size 128
.venv310/bin/python -m rice_reserve evaluate --output artifacts/reproduction --seeds 0 1 2 3 4 --eval-per-regime 512 --validation-per-regime 128
MPLCONFIGDIR=/tmp/asean-rice-matplotlib .venv310/bin/python -m rice_reserve plot --results artifacts/reproduction --output artifacts/reproduction_figures
.venv310/bin/python -m rice_reserve verify --results artifacts/reproduction
```

Resume an interrupted full run toward the same total budget:

```bash
.venv310/bin/python -u -m rice_reserve train --output artifacts/reproduction --seeds 0 1 2 3 4 --updates 400 --batch-size 128 --resume
```

Checkpoints include all national networks, optimizer states, sampling RNG state, episode cursor, configuration, feature schema and source hashes. Atomic saves occur every 25 updates and at completion; resume rejects incompatible settings or code. An interruption can lose at most 24 updates. Training is deterministic on the recorded stack; other PyTorch builds or CPU architectures may differ numerically.

Verify the published run and regenerate its figures without training:

```bash
.venv310/bin/python -m rice_reserve verify --results results/main
MPLCONFIGDIR=/tmp/asean-rice-matplotlib .venv310/bin/python -m rice_reserve plot --results results/main --output figures
.venv310/bin/python -m rice_reserve replay --results results/main --save artifacts/replayed_episode.json
```

The verifier reloads all ten policy triples, independently reproduces every held-out row, retunes the baseline on validation, checks all means and uncertainty estimates, replays both complete traces, checks source/model hashes and records artifact hashes. The complete run was independently verified: **14,336 held-out rows**, **2,560 validation candidate/scenario rows**, all ten policy triples, and both complete selected traces reproduce. Recorded training took 968.14 seconds (16.14 minutes), excluding startup, testing, evaluation and plotting. See the [verification certificate](results/main/verification.json) and [execution notes](docs/execution.md). For a fast engineering run, use `train --updates 8 --batch-size 32 --seeds 0`, then `evaluate --seeds 0 --eval-per-regime 16 --validation-per-regime 16 --expected-updates 8 --expected-batch-size 32`, with the same fresh output directory.

Code entry points: [environment](rice_reserve/env.py), [independent PPO](rice_reserve/learning.py), [baseline policies](rice_reserve/baselines.py), [evaluation and paired analysis](rice_reserve/experiment.py), [verification](rice_reserve/verify.py), [figure generation](rice_reserve/figures.py). This is an exploratory working paper, not a peer-reviewed policy recommendation.
