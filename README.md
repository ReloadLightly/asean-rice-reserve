# Can governments insure one another with rice promises?

**ASEAN Rice Reserve · Four experiments with autonomous governments**

## Abstract

When national governments control rice stocks and face uncertain harvests, does allowing voluntary, binding supply commitments before a crisis reduce shortages relative to negotiating only afterwards? We train three independent national PPO policies in a conserved-inventory PettingZoo game, comparing spot trading with the same spot market plus advance contracts. Five paired training seeds each receive 51,200 seasons per treatment; final policies face the same 1,024 held-out shock paths. Advance access increases mean regional unmet demand from **10.641 to 11.541 kt** (paired difference +0.899; 95% seed-t interval -0.324 to 2.122). Four seed pairs worsen and one ties. Every final deterministic policy triple follows a fixed action sequence across the held-out panel: the governments did not adjust their most probable decisions to the shock or forecast. A validation-tuned threshold rule performs substantially better than either learned treatment. The result concerns a synthetic reserve-scale economy with fixed prices and perfect enforcement; it is not an estimated effect of APTERR in practice.

**Follow-up (E2).** The action probabilities underneath those fixed decisions do respond to scarcity and commitments. Against a control that samples the same ordinary trading tendencies using only legal choices, the five advance policies reduced regional unmet demand by **1.25 tonnes per season**, about 0.011% of the control mean. The spot estimate was **0.21 tonnes more** unmet demand, with an interval spanning zero. Most of the improvement over deterministic execution came from sampling itself. [E2 results and decision figure](#8-do-the-governments-use-information-when-they-sample-their-actions)

**Learning when to buy (E3).** Training only the final buyer on its national reward improved Indonesia’s and Thailand’s purchasing decisions. The two countries saved on unnecessary imports and left more rice with their suppliers. Across all three focal roles, the share of consequential decisions that were nationally optimal rose from **60.4% to 96.1%** with familiar partners. The gains carried over to new pairings of familiar partners. With entirely held-out partners, only the Philippines received offers and its archived buyer was already optimal. [E3 results](#9-can-one-government-learn-when-to-buy)

**Standby procurement (E4).** A Vietnamese standby agreement can save the Philippines time when a call beats an ordinary order placed before the shock. At 42 extra days of commercial handling, a stock-and-arrivals rule saved **64,771 tonne-days** per season and the learned governments saved **10,145** on average. The five-seed interval for the learned saving included zero. Vietnam sometimes gained sales and met its own needs, but calls on stock its households needed were costly. [E4 comparison and shipment replay](#10-does-a-standby-rice-agreement-shorten-the-philippine-wait)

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

The substantive negative finding is a failure of decentralized learning in this setting. Permission to commit creates more trades and sometimes redundant obligations, without producing adaptive insurance under deterministic execution. The aggregate comparison cannot separate a poor learned policy from a poor institution. The much better threshold benchmark shows that physical scarcity alone does not explain the PPO results; the planner’s remaining shortages show that trading cannot remove every correlated-shock deficit.

The fixed price matters. After a favorable warning, the synthetic probability of being hit is 7/22. For an Indonesian or Thai exporter promising 2 kt without offsetting imports or later replacement, the expected extra shortage penalty is `10 × 2 × 7/22 = 6.36`, against receipts of 2. A spot export from a known surplus can avoid that risk. Higher negotiated prices, contingent quantities, stronger forecasts or repeated relationships could change the incentives; none is tested here.

This first study does not establish a Nash equilibrium or PPO convergence. It tests a fixed training budget, one reward/price regime, one forecast quality and one capacity setting. The institutional contrast includes the extra advance bargaining opportunity. Five training seeds give limited precision; policies are evaluated within the same synthetic distribution, without cross-seed partner matching. Enforcement is perfect, stocks are assumed available, harvests become public, and each season ends without a value for retained rice. The planner relaxes consent and message limits. Country names identify the earmark source, not empirical estimates of national behavior. These limits constrain the result rather than making a negative result uninformative.

## 8. Do the governments use information when they sample their actions?

E2 reopens the ten frozen E1 checkpoints. A government can choose the same most probable offer in every season and still adjust its willingness to make that offer as harvests change. To test whether the adjustment helps anyone, we compare three ways of executing each policy on every one of the model’s 208 possible harvest and forecast combinations, weighted by its exact probability.

The first execution chooses the most probable legal action. The second samples from the actor’s full probabilities. The third samples from a control fitted on independent seasons, averaging the actor’s probabilities separately for each country, stage and exact set of legal actions. For example, the control can learn how often this Indonesian policy usually buys both offers when both are legal. Its purchase probability in that situation is fixed whether Indonesia already has enough rice or faces a shortfall. Both sampling methods and both treatments use the same underlying uniform random numbers to draw their actions. All stocks, prices, forecasts, transport rules, and network weights come from E1. [Protocol committed before evaluation](e2/PROTOCOL.md) · [Exact scenario probabilities](results/e2/support.csv).

**Regional shortages.** Sampling makes the largest difference in the advance treatment. The learned probabilities reduce shortages by 195.2 tonnes per season relative to always taking the most probable action. The mask-only control achieves 194.0 tonnes of that reduction on its own. The remaining difference measures what the policies gained or lost by using information beyond legal choices.

| Treatment | Highest probability (kt) | Learned sampling (kt) | Mask only (kt) | Learned − mask only (tonnes) | MC interval (tonnes) | Training-seed interval (tonnes) |
|---|---:|---:|---:|---:|---:|---:|
| Spot | 10.5833 | 10.5784 | 10.5782 | +0.21 | [-0.10, +0.51] | [-0.37, +0.78] |
| Advance + spot | 11.4833 | 11.2881 | 11.2894 | -1.25 | [-1.83, -0.67] | [-2.41, -0.09] |

The E1 panel means (10.641 and 11.541 kt) reproduce. The table instead integrates over the exact population, giving slightly different modal means. All ten modal action sequences remain constant across that entire population. For the sampled estimates we used 64 independent blocks, 5,242,880 reference seasons, and 8,519,680 stochastic evaluation seasons. Each block refits the control and makes 32 evaluation draws per scenario. The largest of the ten nominal 95% Monte Carlo half-widths for the paired regional effect was 1.32 tonnes (target 2). The 95% Monte Carlo (MC) intervals above describe these fixed checkpoints and adjust for the four planned precision checks. The separate 95% training-seed intervals describe variation over the five checkpoint pairs. [Exact enumeration](results/e2/exact_spot.csv) also gives the stochastic spot outcomes without action-sampling error. [All checkpoint levels](results/e2/checkpoint_summary.csv) · [Paired differences and MC errors](results/e2/checkpoint_contrasts.csv).

| Learned minus mask only, tonnes per season | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---:|---:|---:|---:|---:|
| Spot | +0.13 | +0.14 | -0.22 | -0.01 | +0.99 |
| Advance | -0.51 | -2.08 | -1.72 | -1.94 | -0.01 |

**National outcomes.** Negative values mean that observing the economic state lowered the quantity in that column. A government’s loss counts its own shortage, purchase costs, freight and sale receipts. Each contrast changes the behavior of all three governments together.

| Country | Spot shortage change (tonnes) | Advance shortage change (tonnes) | Spot national loss change | Advance national loss change |
|---|---:|---:|---:|---:|
| Indonesia | +0.00 | -0.07 | +0.00009 | -0.00133 |
| Philippines | +0.16 | -0.49 | +0.00155 | -0.00462 |
| Thailand | +0.05 | -0.69 | +0.00047 | -0.00650 |

With advance trading, the Philippines and Thailand accounted for almost all of the measured shortage reduction. Both also reduced their national loss, with Monte Carlo intervals below zero for these fixed checkpoints. Indonesia’s estimated change was smaller and its interval includes zero. Across training seeds, the interval for each country’s national loss includes zero in both treatments. [Country estimates and both uncertainty measures](results/e2/seed_summary.csv).

**One decision.** In the episode from Figure 3, Indonesia held 18 kt against demand of 22. The Philippines and Thailand each offered another 2 kt at spot. We kept both offers, forecasts, harvests and legal choices fixed and varied whether Indonesia already had 4 kt of imports under contract. Without the contracts, seed 0 bought both offers with probability **99.4984%**. With the contracts, when declining would have met demand exactly, that probability rose to **99.5021%**. Expected spot imports increased by 74 kg. Indonesia’s expected national loss in the covered state was 8.789, compared with 4.400 for declining. Expected regional unmet demand was 3.992 kt, compared with 1 kt for declining. Against the fitted mask-only policy in the covered state, the learned distribution increased expected regional shortage by 1.38 tonnes and Indonesia’s loss by 0.00189 cost units. The signed imports barely changed this government’s willingness to buy.

![Indonesia’s need, probability of accepting both offers, and resulting national and regional outcomes](figures/e2_decision.svg)

**Figure 4.** Indonesia faces two offers under four feasible combinations of harvest loss and signed imports. Every plotted state permits the same four responses. The consequences of each action come from settling it in the E1 environment. The mask-only distribution is fixed across the four states for a given checkpoint and reference fit. Seed 0 had 4,926–5,102 matching visits in each 8,192-season reference fit. Seeds 1, 3 and 4 required the fallback in 62, 64 and 64 of 64 fits, respectively. Their control comparisons in these constructed histories are particularly uncertain. [Decision evidence](results/e2/decision.json) · [Download PNG](figures/e2_decision.png).

**Information and coverage.** Probabilities moved even on the constant modal paths. The largest within-mask action-probability range was 3.15 percentage points for Thailand’s spot offer in seed 4. All five alternatives were legal in every scenario. Control cells average probability vectors from 8,192 independent reference episodes per checkpoint per fit. A cell with one visit uses that vector. An unseen mask uses its country-stage mean restricted to legal actions, with uniform legal probabilities if needed. Unseen cells accounted for 0.0017% of probability-weighted decisions during mask-only execution. The same fallback can carry much more weight in a deliberately constructed decision, as Figure 4 shows. [Within-mask variation](results/e2/modal_probability_response.csv) · [Coverage by mask and checkpoint](results/e2/coverage.csv).

The comparisons describe these archived governments in one synthetic economy. The small regional differences depend on the treatment and partner policies. Finite reference fits, very rare masks and five training seeds limit what can be inferred about other trained governments. E2 measures sensitivity at deployment. Establishing when it arose would require earlier checkpoints.

To reproduce E2 from the checkout using the Python environment below, run

```bash
bash e2/reproduce.sh artifacts/e2-reproduction
```

The command also verifies the published E1 results in a temporary copy. The [E2 file guide](e2/README.md) describes the per-checkpoint estimates, fitted controls, decision evidence and checks.

## 9. Can one government learn when to buy?

E3 gives one government control of its final spot acceptance. Archived policies fix every earlier decision and both partners’ simultaneous choices. Prices, transport capacity and settlement follow the E1 rules. We rotate the learning role through the three countries. A neural network with two hidden layers estimates national reward for each legal action from the focal observation. Only the **chosen** action receives a reward target. During training the buyer explores legal actions and receives its terminal reward. A second learner estimates mean reward for each action using only the legal mask. Each receives 65,536 national rewards. Training uses five independent seeds per country and both trading treatments. No learner sees a foregone payoff or an answer from the reference. [Protocol committed before training](e3/PROTOCOL.md).

A lineup assigns archive seeds to the two partners in their original country order. For example, when Indonesia learns, **02** means the Philippines uses seed 0 and Thailand seed 2. Training sees 00 and 22. Evaluation adds 02 and 20, which recombine familiar partners, and 33 and 44, which use entirely held-out partner policies. The focal government always uses its seed-0 archived policy up to the last decision.

**What was attainable?** For each specified lineup and institution, we settle every legal final action on all 208 weighted scenarios. We group histories by the focal government’s complete observation and mask, average the national loss of each action **within that group**, then choose the lowest loss. This respects a government’s uncertainty about whether another buyer is simultaneously accepting one of its exports. Choosing any tied optimum earns full credit. When reporting the reference’s effect on suppliers we mix equally across tied best actions.

Indonesia supplies a hand check. Its 18 kt on hand face demand of 22 kt and two spot offers of 2 kt each. With no signed imports, national losses from declining, buying just from the Philippines, buying just from Thailand, and buying both are **40, 22.2, 22.2, 4.4**. With 4 kt already contracted the same actions cost **4.4, 6.6, 6.6, 8.8**. The reference selects both in the first case and neither in the second. The tests also cover indistinguishable observations with different simultaneous exports. [Reference and accounting tests](tests/test_e3_evaluate.py).

**Natural seasons.** The table averages the three focal roles equally. Each role faces both lineups and both treatments within each partner group. A choice is consequential when at least two legal actions give different expected national losses given the buyer’s information. Excess loss is the difference from the best attainable decision in synthetic national cost units, averaged over **all** seasons, including forced passes.

| Partner exposure | Seasons with a consequential choice | Excess loss, archived | Excess loss, mask only | Excess loss, full observation | Regional unmet, archived → full (kt) |
|---|---:|---:|---:|---:|---:|
| Familiar (00, 22) | 50.0% | 0.642 | 0.642 | 0.044 | 11.792 → 11.350 |
| New pairings (02, 20) | 58.3% | 0.642 | 1.431 | 0.044 | 11.792 → 11.364 |
| Held-out partners (33, 44) | 16.7% | 0.000 | 1.136 | 0.054 | 10.569 → 10.568 |

With familiar partners, every learner bought when it began short and had an offer. Indonesia declined all offers in **84.9%** of initially covered decisions and Thailand in **100%**. Their archived buyers always bought in those states. The Philippines already made the nationally optimal choice throughout familiar play, including buying when an outgoing spot shipment would leave it short. Across the three roles the full learner chose a national optimum in **96.1%** of consequential decisions with familiar partners and **96.7%** with new pairings. All five seeds improved on the archived buyer in the pooled familiar comparison. The five training-seed means for familiar excess loss ranged from 0 to 0.057 cost units. Evaluation covers the full weighted scenario distribution and uses deterministic actions, so these estimates have no evaluation sampling error. [Outcomes and seed-level uncertainty](results/e3/pooled_results.csv) · [Individual seeds](results/e3/pooled_by_seed.csv).

![Excess national loss by focal government and frozen partner lineup for the archive, mask-only learner, and full-observation learner](figures/e3_regret.svg)

**Figure 5.** Each cell averages the two trading treatments. A dash marks a lineup where the focal country never had a consequential choice. Indonesia and Thailand received no spot offers from the entirely held-out partner policies. The Philippines was the only test of transfer to those partners. Its archived actor attained zero excess loss in both lineups. The Philippines had seen offers only from Thailand during training. Accepting an Indonesian offer in lineup 33 required an action that had never received a sampled reward. Four learner seeds nevertheless matched the archive throughout. Seed 3 declined Indonesia’s 2 kt offer whenever the Philippines was initially covered under advance trading in lineup 33. It held 24 kt against demand of 23, but simultaneously exported 2 kt to Indonesia. Declining the reciprocal purchase left 1 kt unmet and raised national loss from 0.4 to 8.2 on those decisions. Across all five seeds and held-out contexts, excess Philippine loss averaged **0.163** for the full learner and **3.408** for the mask-only learner. [Results by country, lineup, treatment and shock regime](results/e3/evaluation.csv).

**Balanced challenges.** Fifteen of the 36 country × lineup × treatment combinations contained offers both when the buyer was short and when it was covered. Within each of these combinations we give the two groups equal weight. On the six familiar combinations, learned excess loss averaged **0.062**, compared with **1.283** for both the archive and the mask-only learner. On the seven recombined combinations the corresponding means were **0.053, 1.100 and 2.214**. On the two held-out combinations, both Philippine, they were **0.390, 0.000 and 6.400**. These figures measure decisions when a buyer has a choice. The natural-season table gives the frequency and population impact of those opportunities. [Challenge coverage](results/e3/challenge_availability.csv).

**Who gained?** Each row below replaces only the named buyer. Changes are relative to its archived actor per natural season, averaging all six lineups, both treatments and five training seeds. A negative shortage change means people in that country received more rice.

| Retrained buyer | Change in buyer’s national loss | Indonesia shortage (kt) | Philippine shortage (kt) | Thai shortage (kt) | Regional shortage (kt) |
|---|---:|---:|---:|---:|---:|
| Indonesia | −0.890 | 0 | −0.308 | −0.311 | −0.619 |
| Philippines | +0.054 | −0.008 | +0.007 | 0 | −0.001 |
| Thailand | −0.306 | 0 | −0.250 | 0 | −0.250 |

Indonesia’s better decisions saved purchase costs while its own shortage stayed the same. In the **29.1%** of its natural seasons where its choice strictly improved on the archived choice in expected national loss, shortages fell by an average **1.059 kt** in the Philippines and **1.069 kt** in Thailand. Thailand improved its choice in **13.9%** of its seasons. In those seasons its own shortage stayed the same and Philippine shortages fell by **1.800 kt**. No country’s shortage increased on either buyer’s improving decisions. The Philippine learner had no strictly improving choice relative to its archive. Its occasional costly refusals kept more rice in Indonesia at the expense of Philippine households. [Paired shortage changes on improving decisions](results/e3/spillovers.csv).

**The same season, three outcomes.** In the prespecified E1 season, Indonesia already had exactly enough rice through two signed 2 kt imports. Its archived buyer accepted both additional 2 kt spot offers. The seed-0 learner kept the Philippine offer and declined Thailand’s. Indonesia saved 2.2 cost units and still met demand. Thailand kept the 2 kt and eliminated its 1 kt shortage. Philippine unmet demand stayed at 3 kt. The reference would also decline the Philippine offer, reducing that country’s shortage to 1 kt.

| Indonesian spot choice | Indonesian national loss | Indonesia unmet (kt) | Philippines unmet (kt) | Thailand unmet (kt) | Region unmet (kt) |
|---|---:|---:|---:|---:|---:|
| Archived · buy both | 8.8 | 0 | 3 | 1 | 4 |
| Learned · buy from the Philippines | 6.6 | 0 | 3 | 0 | 3 |
| Attainable · decline both | 4.4 | 0 | 1 | 0 | 1 |

The replay shows a partially corrected decision. The comparison over all seasons establishes how often the change helped. The archived suppliers never respond to a change in the buyer’s policy, and the finite synthetic economy supports few partner behaviors. This experiment measures a single government’s ability to adapt its final purchase with those partners fixed. The full and mask-only learners also use different value estimators. Pooling identical observations across the four contexts within each partner group gave the same attainable national loss as optimizing each context separately, for all three countries. [Shared-policy check](results/e3/shared_reference.csv).

This command replays the matched season from the published checkpoint and prints all three national accounts.

```bash
.venv310/bin/python -m e3.episode --output results/e3
```

The following command reproduces training, exact evaluation, the matched season, the figure and the independent audit using the existing CPU environment.

```bash
bash e3/reproduce.sh artifacts/e3-reproduction
```

All 66 repository tests passed. A second settlement implementation independently reproduced the 612 population outcome rows across 36 contexts, and the E1 and E2 archive hashes matched their published certificates. [Verification](results/e3/audit.json) · [Run and data guide](e3/README.md) · [Full country, lineup and treatment results](results/e3/evaluation.csv) · [Matched season with all three national accounts](results/e3/matched_season.json).

## 10. Does a standby rice agreement shorten the Philippine wait?

The EAERR pilot supplies an observed case. Following Typhoon Ketsana in September 2009, the Philippines invoked a 10,000-tonne Vietnamese agreement in February 2010. The study reports completed delivery in March. Separately, the Philippine National Food Authority held a commercial tender on November 4, 2009 for 250,000 metric tonnes of the following year’s requirements. The tender followed Ketsana and preceded the February call. The stated January–April 2010 arrival window was a schedule and the report preceded award. Neither source gives a matched ordinary delivery time. E4 uses the pilot quantity to set the maximum standby commitment and the reported Vinafoods bid of $480/t as a common price assumption. Every day count in the comparison is synthetic. [Regional Food Security Study, p. 13](https://openjicareport.jica.go.jp/pdf/12145538.pdf#page=18) · [Contemporaneous tender report](https://www.philstar.com/business/2009/11/05/520027/nfa-holds-tender-250000-metric-tons-rice-imports).

Vietnam and the Philippines each learn their own policy through repeated procurement seasons. Both markets permit commercial orders on day 0, before need is known, and on day 7, when emergency need falls due. Vietnam chooses how much stock to list alongside a finite outside supplier. The standby regime adds a voluntary Vietnamese offer, a Philippine signature, and a later choice to call any signed lots. Each sold tonne is set aside immediately. Dispatch occurs one day after a call or after one day plus the specified commercial delay for an ordinary order. Each shipment then sails for the same five or nine days on that season’s transport path. When the extra delay is zero, equivalent orders arrive together.

The Philippines pays the same landed price on both channels and seeks to minimize procurement costs, waiting time and unmet demand. Vietnam earns net sale proceeds and bears the costs of earmarking rice and missing domestic demand. Each government learns from its own terminal payoff by averaging returns to its chosen actions. Five independent training seeds per regime each receive 65,536 seasons. A fixed ordering rule uses stocks, warnings and expected arrivals. All policies face the same 1,024 held-out draws at each of the four commercial delays. [Prices, national objectives, information and seed rules](e4/PROTOCOL.md).

Our primary measure adds the Philippine tonnes still outstanding at the end of each day from day 7 through day 69. For example, if 1,000 tonnes are due on day 7 and arrive on day 10, the backlog is 1,000 tonnes on days 7, 8 and 9. The shipment contributes **3,000 tonne-days**. A government that never orders rice continues to accumulate waiting time. We also measure unmet tonnes on day 21, after that day’s arrivals.

**Waiting for rice.** At 21 and 42 extra days of commercial handling, standby shortened the average wait under both policy methods. The fixed rule saved 25,908 and 64,771 tonne-days per season. The learned governments saved 4,088 and 10,145. Across five independent training seeds, the interval for the learned effect included both a longer and a shorter wait at every delay.

| Extra commercial days | Learned commercial-only wait | Learned standby wait | Learned tonne-days saved [95% seed interval] | Rule tonne-days saved |
|---|---:|---:|---:|---:|
| 0 | 19,214 | 20,389 | −1,175 [−5,091, 2,742] | −8,003 |
| 7 | 67,932 | 66,489 | 1,442 [−723, 3,608] | 0 |
| 21 | 185,920 | 181,832 | 4,088 [−9,501, 17,677] | 25,908 |
| 42 | 348,314 | 338,170 | 10,145 [−5,438, 25,727] | 64,771 |

![Philippine tonne-days saved by standby at four commercial handling delays, with individual training seeds, mean, seed intervals and fixed ordering rule](figures/e4_wait.svg)

**Figure 6.** Higher means less waiting under standby. Each point compares the same 1,024 seasons across regimes. At 42 days the paired scenario standard error was 528 tonne-days for the learned comparison. The much wider interval in the figure measures variation across training seeds.

The rule shows why advance commercial orders matter. A day-0 ordinary order gets a seven-day head start on a day-7 call. With equal handling times the rule sometimes deferred an order and made households wait longer. At seven extra commercial days the two orders arrived together, so the rule changed purchasing costs without changing waiting time. At 21 or 42 extra days the call beat the early commercial order by 14 or 35 days. In both cases the rule cut day-21 unmet need by 1,851 t per season and preserved Vietnam’s domestic supply. Vietnam nevertheless lost about $62,000 in net proceeds per season through fewer sales and the cost of holding signed rice. [Outcomes for both methods](results/e4/summary.csv).

**National accounts and uptake.** Each entry below is a mean per season for the learned governments. Arrows run from commercial-only to standby. The three rates are percentages of all standby-regime seasons. All outstanding Philippine demand was eventually served by day 70 in both methods and regimes.

| Extra days | PH unmet on day 21 (t) | PH purchases incl. freight ($m) | VN domestic shortage (t) | VN net proceeds ($000) | Offered / signed / called |
|---|---:|---:|---:|---:|---:|
| 0 | 0 → 0 | 4.498 → 4.569 | 0 → 40 | 51.6 → 61.8 | 30.1% / 11.6% / 2.8% |
| 7 | 478 → 425 | 4.630 → 4.794 | 0 → 58 | 53.0 → 51.8 | 10.0% / 4.9% / 2.4% |
| 21 | 7,388 → 7,202 | 4.099 → 4.168 | 0 → 97 | 139.5 → 144.3 | 5.0% / 5.0% / 3.7% |
| 42 | 7,388 → 7,202 | 3.951 → 4.047 | 0 → 97 | 179.3 → 179.2 | 5.0% / 5.0% / 3.7% |

At 42 days, Philippine national loss fell by $155,000 per season on average. Vietnam earned nearly the same net proceeds, but the domestic shortage penalty reduced its national payoff by $87,090. Both national-objective intervals span zero. At each of the two longest delays, only one of the five learned pairs made any calls. At 42 days the other four pairs saved 5,212 tonne-days on average through changes in ordinary procurement alone. Separately trained commercial ordering and listing policies can differ even in seasons without a contract. The tables therefore measure the effect of making standby available to learning governments. [Per-seed decisions and uncertainty](results/e4/by_seed.csv).

**When interests aligned or diverged.** At 42 days there were 190 calls across 5,120 paired seed–seasons. In 91 of them Vietnam began with one lot above its eventual domestic claim. Across those called seasons the Philippines saved 157,692 tonne-days on average, Vietnam gained $207,967 in average national payoff and had no extra domestic shortage. Both national objectives improved together in 53 of those 91 comparisons. In the other 38, Vietnam could have sold the same rice commercially and the standby sale added $25,000 in carrying costs. In the other 99 calls Vietnam began with exactly enough for its own claim. The Philippines saved 162,626 tonne-days on average. Vietnam gained $375,000 in net proceeds but left 5,000 domestic tonnes unmet in each case, reducing its national payoff by $4.125m. Vietnam learned its domestic claim only after signing. These comparisons describe the seasons the learned pair selected for a call. The choice to call was endogenous, and one training seed supplied all 190 calls at this delay. Across the full panel, the five-seed intervals for both national objectives included zero at every delay. [Called seasons and paired outcomes](results/e4/called_seasons.csv) · [All seasons by opening stocks and needs](results/e4/subgroups.csv).

**Matched season.** The prespecified seed-0 pair never called at 21 extra days, so the selection rule returned the first held-out draw. On day 0 Vietnam saw 10,000 t in stock and did not yet know its domestic claim. It offered and listed zero. The Philippines saw empty stores, a high warning and a five-day sailing time. It ordered 15,000 t from the outside supplier. On day 7 the Philippines learned it needed all 15,000 t and could see its order was due on day 27. It placed no further order. Vietnam learned that its own claim was 10,000 t and retained the stock to meet it. In both regimes the outside shipment dispatched on day 22, arrived on day 27 and cost $7.5m. The 20-day wait on 15,000 t totaled **300,000 tonne-days**. Vietnam had zero net proceeds and zero shortage. [Actions, observations and shipment ledger](results/e4/matched_episode.json).

**Scope and checks.** The two channels share ships’ transit times and prices, and an outside supplier can cover up to 15,000 t. Governments know the delay setting in advance. Rice has no terminal resale value, and the Philippines pays no option premium. Different storage costs, risk, procurement practices or compensation could change Vietnam’s incentive to offer. Five training seeds show substantial variation in whether a government participates. All 100 repository tests passed. A separate ledger reconstruction verified 3,737 shipments across 3,072 distinct policy–scenario traces, including national rewards, deadlines and daily backlogs. The equal-speed test makes equivalent 5,000 t purchases on day 7 through both channels. Both dispatch on day 8, arrive on day 17, and contribute 50,000 tonne-days. [Independent audit](results/e4/verification.json) · [Accounting and timing tests](tests/test_e4_env.py).

Reproduce E4 with the existing local CPU environment.

```bash
bash e4/reproduce.sh artifacts/e4-reproduction
```

Replay the published matched season and inspect what each government knew at each decision.

```bash
.venv310/bin/python -m e4.episode --output results/e4
```

[Data and run guide](e4/README.md) · [Paired outcomes by training seed](results/e4/by_seed.csv) · [Independent shipment audit](results/e4/verification.json).

## 11. Reproduce and inspect E1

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
