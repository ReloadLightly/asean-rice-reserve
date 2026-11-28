# E4 data and replication

E4 is a two-government procurement game. All quantities in decisions and physical event records are 5,000-tonne lots unless the field explicitly names tonnes. Monetary outcomes are model dollars. Both routes share the $480/t rice price, $20/t freight and each season’s sailing time. The additional commercial handling time is an assumption varied by design. The regional study reports the pilot quantity in tons. We use its numerical scale as 10,000 metric tonnes in the model. The tender report explicitly uses metric tonnes. The [prospective protocol](PROTOCOL.md) gives the historical evidence, state distribution, payoffs, training budget and held-out analysis.

## Run locally

From the repository root, with the Python 3.10 environment described in the scientific README, run

```bash
bash e4/reproduce.sh artifacts/e4-reproduction
```

The command checks the archived experiments, trains or resumes independent government pairs, deploys their final policies, plots the delay comparison, replays the selected season and audits the results. Completed checkpoints contain every national action count and reward sum, the pooled values used for previously unseen observations, three random generator states and training-source hashes. Each training job writes its own directory. The same seed generates the same training stock, shock and transport path across regimes. Country-specific exploration streams are independent. An interruption between saves can lose up to one 8,192-season block from that job.

To inspect the two published policy pairs on the selected season, run

```bash
.venv310/bin/python -m e4.episode --output results/e4
```

To check the released shipment traces and analysis using the independent ledger reconstruction, run

```bash
.venv310/bin/python -m e4.verify --output results/e4
```

## What a policy can observe

The table key identifies the acting country’s stage, regime, handling delay, sailing time, public offer/listing and agreement quantities, and exact legal actions. A Philippine key also records its available inventory, private warning, revealed and remaining need when known, previous orders, receipts, external commercial supply available and its outstanding orders. A Vietnamese key records its own inventory, free stock, domestic claim when known, sales, departures and its own pending exports. Each observed pipeline entry carries its origin, channel, quantity, shipping status, dispatch date and ETA. Decisions use the current observation. The trace’s scenario header is available to the auditor.

Action values are the mean sampled terminal national rewards for that country, stage, observation and action. An untried action in an encountered state starts at zero, which can be optimistic when national rewards are negative. An entirely unseen state uses pooled sampled returns for the same government, stage and legal choices. Greedy ties favor the first legal quantity. Per-stage state and action visitation counts are saved with each checkpoint.

## Reading the outputs

| File | Unit of observation and interpretation |
|---|---|
| [scenarios.csv](../results/e4/scenarios.csv) | Each of the 1,024 held-out draws, in selection order. Repeated physical scenarios have the same identifier. |
| [training](../results/e4/training) | One checkpoint, training curve and settings report for each training seed and regime. The two governments own distinct action-value tables. |
| [traces.jsonl.gz](../results/e4/traces.jsonl.gz) | One compressed JSON record per method, seed, regime, delay and distinct scenario. Includes the two governments’ seven turns with observable information, primitive ledger events, exogenous inputs and final accounts. |
| [cases.csv](../results/e4/cases.csv) | Outcomes and the trace identifier for the same case. Multiply by the number of held-out draws of that scenario when averaging. |
| [by_seed.csv](../results/e4/by_seed.csv) | Paired mean levels and standby-minus-commercial differences for every outcome and delay, for each training seed. The fixed rule uses seed −1. |
| [summary.csv](../results/e4/summary.csv) | Average levels, paired effects, between-seed SD and descriptive 95% t intervals. The scenario SE uses the 1,024 paired draws after averaging the policies’ effects on each draw. A condition with zero denominator has a blank rate. |
| [subgroups.csv](../results/e4/subgroups.csv) | Supplementary breakdown by Philippine need net of opening stock and, separately, by Vietnam’s opening stock less its domestic claim. Both are properties of the shared scenario. |
| [called_seasons.csv](../results/e4/called_seasons.csv) | Supplementary comparisons conditional on a positive standby call, paired with the same seed, delay and draw under commercial-only procurement. Conditioning on the call selects seasons and buyers. |
| [coverage.csv](../results/e4/coverage.csv) | Number of deployed decisions with multiple legal actions, by training seed, government, stage, delay and regime. “Exact” uses the trained state, “pooled” the same stage and legal set, “lowest” the lowest-code fallback. The chosen-action indicator records whether that action had a sampled return under the lookup used. |
| [matched_episode.json](../results/e4/matched_episode.json) | The prespecified two-regime comparison, including both agents’ observations, decisions, orders, dispatches, arrivals and payoffs. |
| [evaluation_manifest.json](../results/e4/evaluation_manifest.json) · [verification.json](../results/e4/verification.json) · [release.json](../results/e4/release.json) | Evaluation sources and checkpoints, independent verification of physical accounts and paired estimates, and checksums for the release. The release check also reloads all policies, replays every published decision path and checks paired training-stream digests. |

The sign of a reported difference is always standby minus commercial. A decrease favors the Philippines for waiting time, unmet need and national loss. An increase favors Vietnam for net proceeds and national reward. The paper’s figure reverses the primary difference to show **tonne-days saved**. Offer, signature and call rates use all seasons. The conditional rates divide signatures by offers and calls by signatures.

A call can replace an ordinary shipment that would arrive later. The original order remains paid for and is still dispatched. Signed but uncalled stock goes back to the Vietnamese free inventory. Selling rice sets it aside immediately even when dispatch will take weeks. Early deliveries remain physically available to meet Philippine need on day 7. The primary endpoint also counts unmet demand in seasons with no purchase, until the common day-70 horizon.
