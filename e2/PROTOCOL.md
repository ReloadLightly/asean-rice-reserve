# E2 protocol · Information in the archived policies

Written before evaluating the stochastic policies or inspecting their probabilities.
The experiment asks whether a country's action distribution responds to its
observations in a way that improves the allocation of rice. E1 is fixed at
`5dac1c0`. Use all ten final checkpoints (spot and advance, paired seeds
0–4), the four original decision stages, legal masks, deliveries, and rewards.
There is no training or model selection. Replicate E1 by running its verifier
against a temporary copy and checking the original certificate's artifact hashes,
the two published shortage means, and the ten trajectory counts.

## Population

Enumerate losses by number of countries hit, affected set (indices in country
order), and loss magnitude, then binary forecasts in lexicographic order.
For k=1,2,3 hits the respective probabilities from `make_scenario` are
1/2, 1/4, 1/4. Divide each by C(3,k) and by 2^k for the specific set and
its 6/10 kt losses. Conditional on the losses, each correct forecast contributes
3/4 and each incorrect forecast 1/4 independently. This gives
(6+12+8)×8 = 208 atoms. Integrate under these weights. Check mass one, the
two equiprobable regimes, each country's hit probability 7/12, warning
probability 13/24, forecast accuracy 3/4, and the joint forecast error law.
The E1 held-out panel is used only for replication and its already selected
decision example.

## Execution and comparison

1. Run the archived actor's highest-probability legal action at each stage.
2. Draw from its full learned masked categorical probabilities.
3. Draw from a table fitted independently for each checkpoint, country, stage,
   and exact legal mask. Sample 8,192 independent reference seasons from the
   true scenario mixture per calibration block, executing the stochastic learned
   policies. Average actor probability vectors over visits in each cell. Use every
   observed cell, including singletons, and record its count. For an unseen mask
   restrict the same country's stage-wide reference mean to its legal actions and
   renormalize, using uniform legal probabilities if the sum is zero. A forced
   choice always has probability one. Record evaluation mask visits and fallback
   use. Neither fitting nor fallback uses evaluation outcomes. This control can
   react to economic conditions through legality and through its partners' moves
   in the mask. Within a given cell it has no other information.

Each evaluation block takes 32 independent action draws per atom and weights
the atom means by exact population probability. Couple all variants and both
treatments within a training seed by common uniforms indexed by scenario,
replicate, stage and country. Use ordinary inverse CDF in E1 action-code order.
The reference and evaluation streams are independent. Use NumPy PCG64 with
SeedSequence([20261128, stream, training_seed, zero_based_block]), stream 0 for
reference, 1 for evaluation. Reinitialize by block. Within reference, draw the
scenario index array first, then the action uniforms. Use the same random inputs
for paired treatments. Keep training seeds independent.

The primary contrast is **learned sampling minus mask-only sampling** in
regional unmet demand (kt/season). Negative favors information use. Report all
three levels and the other two paired differences to distinguish departures from
the modal behavior. Report national loss (10 × shortage + purchases + freight −
sale receipts) and national unmet demand. These estimate the joint effect when
all three policies use their own observations. Attribution of a country's outcome
to that country alone requires a separate intervention. Describe probability
variation within masks, including its magnitude, separately from effects on welfare.

## Precision and uncertainty

Treat an independently fitted reference table and its independent stratified
evaluation block as one replicate. This includes uncertainty from sampling
actions and from estimating the control. Use independent block means to estimate
MC standard errors and two-sided 95% Student-t half-widths. Evaluate at 16, 32,
64 and 128 blocks, stopping at the first look where **every checkpoint's paired
primary half-width is ≤0.002 kt** (2 tonnes), or at 128. Report attained
precision and any shortfall. No stopping criterion uses effect direction,
significance, or seed rankings. These are nominal precision intervals under
repeated looks. Separately summarize the five training-seed effects within each
treatment using equal weights, sample SD, and a descriptive t interval with
four degrees of freedom. The 208 support points are the entire synthetic
population, not 208 independent trained policies. Report treatment comparisons
only as secondary results. Country and probe contrasts are descriptive.

## Decision specified in advance

Use Indonesia's last choice in E1's selected advance episode (seed 0,
scenario 2000000003). Hold the losses at [6,0,0], forecasts at [1,0,0],
and final offers from the Philippines and Thailand at 2 kt each. Compare two
reachable histories where Indonesia has accepted 0 or 4 kt of advance imports
(2 from each supplier in the latter). Indonesia makes no export. Its current
inventory is 18 kt, demand is 22 kt, and the four acceptance actions have the
same mask in both histories. Step the original environment through every feasible
final action to compute its consequences. For all five advance checkpoints,
compare probabilities, expected accepted volume, own loss and regional shortage
under the actor and fitted control; use seed 0 for the E1 illustration.
The signed-minus-unsigned contrast in expected purchases measures adaptation
to prior commitments. Evaluate both histories separately and with equal weight
for the illustration. The population comparison above supplies their natural
frequency along with all other reachable histories.

Complete the decision probe as a 2×2 grid by also setting Indonesia's loss to
10 kt with the same forecast, offers, and two possible ledgers. Report the
scarcity contrast (10 versus 6 at 4 kt signed), and the equal-weight summary of
all four illustrative states. Include MC intervals adjusted across the four
possible precision looks by Bonferroni alongside nominal intervals for the
primary comparison. All block indices start at zero, and evaluation uniforms
have shape [208, 32, 4, 3].
