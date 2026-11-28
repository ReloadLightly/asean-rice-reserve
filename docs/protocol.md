# First experiment: execution protocol

This protocol was written before final held-out evaluation. It is an exploratory
first experiment, not a registered study. Engineering checks may fix implementation
errors; substantive departures from this protocol must be recorded with the results.

## Treatments and outcomes

Compare `spot` with `advance`: the latter enables two extra decision stages before
harvest revelation, offering and accepting voluntary binding commitments. The former
has forced no-ops in those stages. Both have identical spot offer/accept stages,
physical endowments, prices, forecasts, exogenous draws, capacities and arrival times.
Both may refuse every agreement. A promise earmarks existing rice, not uncertain
future production. No rewards for agreement, sharing, or regional welfare are added.

Primary outcome: advance minus spot regional unmet demand (kt) on identical held-out
paths, averaged over independently trained policy triples. Negative favors advance.
Secondary outcomes: unmet demand and penalized national loss by country; national
net trading costs; total freight; promise and delivery networks. Report both localized
and correlated shocks, plus their equal-weight mixture. All results describe the
synthetic reserve-scale model, not estimated effects in ASEAN.

## Splits and training

Training scenario seed is `1_000_000 + 10_000_000 * training_seed + episode_index`.
Use seeds 0–4 independently; initialize matched treatments with the same seed.
Each policy triple trains for 400 PPO updates of 128 complete seasons: 51,200 seasons
per treatment/seed, 512,000 total. Four decision stages produce 2,048,000 parallel
environment transitions. Three independent actor/critic networks are trained on
only their own observations and rewards. No privileged critic, parameter sharing,
cross-run policy selection, or regional reward. Use final checkpoints, deterministic
masked argmax during evaluation, and report the training curves separately.

First run a reduced engineering pass (8 updates × 32 seasons, one seed, both
treatments, 16 validation and 16 evaluation scenarios per regime). It checks the
complete path including saving/loading, tables, figures and replay. Its results
are not scientific evidence. The main budget is fixed before final evaluation.

Validation starts at scenario seed 1,000,000,000 (localized) and 1,100,000,000
(correlated), with 128 scenarios per regime. Tune the reserve-threshold baseline
separately in each treatment over thresholds {-4,-2,0,2,4} kt to minimize regional
penalized loss; ties choose the larger threshold. No RL checkpoint is selected on
validation. Final evaluation starts at 2,000,000,000 and 2,100,000,000, with 512
scenarios per regime, identical for all seeds, treatments and baselines. These
namespaces are disjoint. Finite scenario support means different seeds can yield
identical physical outcomes; held-out refers to draws, not unseen state combinations.

## Baselines and information

National self-insurance retains the same fixed stocks and never trades; stocks are
not optimized as another decision. The reserve-threshold rule sees only the same
observations as the RL agent. The central planner sees realized public harvests at
spot time, allocates rice in 2 kt lots subject to the same inventories, total export
and import capacities and arrival times, and minimizes total shortage penalties plus
freight. It removes consent and bilateral message limits. It is an optimistic physical
benchmark, not a decentralized policy or a clairvoyant pre-harvest agent.

## Uncertainty and illustration

For each training seed, average paired advance-minus-spot differences over the
same evaluation paths. Report all five differences, their mean, sample SD and 95%
Student-t interval (4 degrees of freedom). This measures training variation conditional
on the fixed evaluation panel. Also report a paired two-way bootstrap interval that
resamples training seeds and, within each shock regime, common scenario indices
(2,000 replicates, RNG 8675309), preserving treatment and country pairing. Five
training seeds provide limited precision. Neither interval is a policy-effect claim
outside this synthetic population. Baselines are deterministic and have no training
replicate uncertainty.

Choose the illustrative triple by a declared descriptive rule: training seed 0;
among its held-out episodes with a positive advance commitment, choose the episode
whose absolute regional treatment difference is closest to the median absolute
difference in that subset (ties by scenario seed). If no advance promise occurs,
choose the lowest-seed episode where the treatments take different actions; if
none, choose the lowest seed. This conditions on a commitment for explanation and
is not a representative estimate of promise prevalence or treatment effect. Save
both complete traces on the exact same scenario. A three-frame figure shows promises,
realized harvest losses, and actual deliveries for both treatments.

## Artifacts and stopping

Retain checkpoints including optimizer/RNG state, every update's training metrics,
raw held-out records, validation scores, fixed scenario panels, summary and paired
tables, protocol/config/source hashes, dependency versions, and matched traces.
Checkpoint every 25 updates and at completion; resume toward the same total update
target. Do not stop or retune toward a positive effect or the paper's 44% estimate.
If resources prevent completion, report exact progress and a resume command.
