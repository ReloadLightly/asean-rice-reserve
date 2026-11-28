# E3 · Learning when to accept rice

Design recorded before inspecting E3 policy performance. The starting point is
E2 at `4689208`. E3 changes who controls one final action. All seasons use the
E1 inventories, harvest distribution, prices, capacity, reports, offers,
reservations, simultaneous acceptance, settlement and national rewards.

## Governments, partners and exposure

Run three separate interventions. In each, only Indonesia, the Philippines, or
Thailand replaces its final spot acceptance policy. Its own earlier actions
and its archived final benchmark always use the matching treatment’s seed-0
checkpoint. The other governments use the deterministic masked argmax of their
assigned archived checkpoint at every stage, including final acceptance. Their
final actions are set before the focal intervention, with no access to it.

A lineup gives the archive seeds of the two nonfocal governments in their
original country order (Indonesia, Philippines, Thailand with the focal removed).

| Lineup | During training | Interpretation |
|---|---|---|
| 00, 22 | Yes | Familiar partners and pairings |
| 02, 20 | No | Familiar individual policies in previously unseen pairings |
| 33, 44 | No | Entirely held-out partner policies |

Train one focal policy per country and new training seed, jointly across the
four equally weighted familiar contexts (two lineups × two treatments).
Evaluate each of the six lineups separately in spot-only and advance-plus-spot
seasons. Report the two lineups within each exposure class with equal weight
for summaries; retain every focal-country × lineup × treatment cell. An actor
receives only its original observation and legal mask at the last stage. No
lineup label, other country's warning, or simultaneous partner decision is added.
The mask-only baseline observes just the legal action codes. Deployment uses
deterministic greedy choice with ties broken by lowest action code.

## National reward learning

Train five independent learners and five mask-only comparators per country
(new seeds 0–4) with a fixed 65,536 sampled seasons each. Fit only to the
original terminal reward from the action taken. The learner must explore
different legal actions, including declining every offer. The control sees
the same sampled economic histories and has its own exploratory decisions and
resulting national rewards. The earlier archive never updates. All sampled
histories occur under their prescribed partners. No reference action, foregone
reward, regional reward, partner loss, optimality classification or outcome
from the evaluation is used for training, stopping or selecting a checkpoint.
Report final policies at the budget endpoint.

Use a contextual bandit because acceptance ends the season. The full learner
uses the 36 observed features and a 64–64 ReLU network with five action values.
Regress the chosen action's value on national reward/100 by MSE with Adam
(lr .001, epsilon 1e-8), four passes per batch of 128. There are 512 batches.
Use epsilon-greedy exploration decreasing linearly from 1 to .10, uniformly
among legal actions when exploring. The baseline maintains sampled reward
means per exact mask and action, initially zero, and uses the same exploration
schedule and action uniforms. The architectures differ, so this contrast also
includes their methods of estimating values. Compare each to the archived
actor and the attainable reference separately. NumPy SeedSequence entropy
[20261128,3,stream,training_seed,focal_index,update] separates histories
(stream 0), action uniforms (1), and Torch initialization (2, update 0).

## Attainable reference and outcomes

Use the exact 208 weighted harvest/forecast atoms derived in E2, separately
for each specified frozen lineup, focal country and treatment. At the final
decision, settle every legal focal action while holding fixed the partners'
simultaneous moves in this realization. Group the cases by the focal actor's
**complete observable float vector and exact mask**. Within each group, sum
the probability-weighted national losses for each legal action, divide by the
group mass, then minimize. The population reference integrates those conditional
minima. The order matters when hidden private forecasts or simultaneous exports
can affect the payoff. Test this with aliased observations whose hidden states
favor different actions. A policy choosing any tied best action gets full
optimality credit (absolute loss tolerance 1e-9). For regional and partner
outcomes of the reference itself, mix uniformly over tied optimal actions;
a national tie can allocate very different quantities to its two partners.

The primary outcome is excess national loss above this reference in a natural
season, with lower better. Also report national loss levels, each country's
unmet demand, regional unmet demand, and changes against the archived focal
policy. Show decision opportunities (more than one legal code) separately
from consequential opportunities (conditional expected losses differ by
more than 1e-9). Report optimal choice frequency conditional on consequential
decisions, including how often the focal government buys when initially short
and declines when initially covered. Initial coverage means current inventory
plus signed inbound minus signed outbound covers demand, before new spot trades.
A simultaneous spot export can still affect the eventual shortage.
Show independent training-seed results and descriptive variation; evaluating
deterministic policies on the full finite distribution entails no Monte Carlo
error from evaluation scenarios or final actions.

## Balanced challenges and matched season

The natural panel includes every season, including forced passes. The separate
challenge panel uses only reachable histories with at least two legal actions.
Within each natural cell, allocate half the evaluation probability to initially
covered states and half to initially short states, preserving their relative
natural weights within each stratum. If either is absent the balanced statistic
is unavailable. Recompute the observational reference using these weights.
Neither this balancing nor any imposed offer is used for training. Challenge
results describe discrimination given a choice; the natural frequencies
describe how often it mattered. Analyze untouched policies (33,44) separately
from recombined partners (02,20), and count no-choice transfer cases explicitly.

For hand checks, reuse both versions of the published Indonesia example at
loss 6, identical two 2 kt offers, with zero or 4 kt contracted imports.
These fixtures may impose an offer solely to verify the accounting.
The matched season illustration uses Indonesia, advance lineup 00, learner
seed 0, the E1 episode with [6,0,0] harvest loss and [1,0,0] warnings. Replay
the archived and learned choices on the same prefix in the original PettingZoo
environment and report all three governments' supplies and outcomes. If these
actions match, also report the first natural case in country, lineup
(00,22,02,20,33,44), treatment (spot, advance), and support order where
seed 0 changes the focal choice and any shortage. Mark any such selection.
