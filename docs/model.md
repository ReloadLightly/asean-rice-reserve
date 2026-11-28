# The season, one decision at a time

All rice amounts are **kt of rice** (1,000 metric tonnes), not paddy or dollars.
Money is a synthetic cost unit. Indonesia, the Philippines and Thailand begin with
12, 12 and 15 kt. Normal harvest is 12 kt each and demand is 22, 23 and 24 kt.
These values describe a reserve-scale toy economy; see [source provenance](sources.md).

## Exogenous information

A season has either one affected country (localized) or two/three affected countries
(correlated), each regime with probability 1/2 during training. Within a regime,
affected sets are uniform; in the correlated regime, counts two and three each have
probability 1/2. Each affected country independently loses 6 or 10 kt with equal
probability. Other countries lose zero. Harvest remains nonnegative. Demand and
opening stocks are fixed. Every country privately receives a binary warning of
whether it will be affected, independently correct with probability .75. Neither
the regime nor the realized losses are revealed before advance acceptance. All
realized harvests become public at the spot stage. This public information is an
experimental simplification, not an assertion about actual emergency reporting.

The seeded scenario is drawn independently of all actions and policy randomness.
Matched treatments therefore receive exactly the same forecasts and harvest losses.
An episode is one season, with no carryover, reputational history or future crises.

## Four simultaneous decision stages

1. **Advance offers (time 0).** Each country chooses no offer, or one partner and
   a sale of 2 or 4 kt. It can offer only unreserved opening stock within its remaining
   6 kt seasonal export capacity and the buyer's remaining 8 kt import capacity.
   A proposal alone reserves nothing. Other countries cannot see proposals not
   addressed to them. In the spot-only treatment every action here is a forced pass.
2. **Advance acceptance (time 0).** Each recipient can accept any feasible subset
   of its incoming offers, including none. Acceptance reserves the seller's physical
   rice and both countries' relevant transport capacity. The public contract ledger
   is updated after simultaneous decisions; there is no country-order advantage.
   No country can promise the same rice twice. The price is fixed at 1 cost unit/kt.
   Contracts are unconditional, perfectly enforced deliveries: an exporter cannot
   revoke them after a bad harvest. These enforcement and price choices simplify
   the institution substantially.
3. **Public harvest and spot offers (time 1).** Harvest arrives locally. All realized
   losses become public. Each country may again decline or offer 2/4 kt to one partner.
   Existing obligations still reserve rice and capacity. Promised incoming rice
   cannot finance an outgoing shipment. Both treatments have this identical stage.
4. **Spot acceptance (time 1).** Each recipient chooses any feasible subset of offers.
   Accepted spot agreements reserve rice exactly like advance agreements. Rejected
   offers expire. There are no automatic trades or mandatory acceptances.

After the fourth decision, all signed contracts dispatch at time 2, reducing warehouse
inventory and increasing in-transit rice. All shipments arrive at time 3. Payment
and buyer-paid freight of .1 cost units/kt occur on arrival. At time 4, each country
serves demand from its resulting inventory. Remaining rice stays in storage with
zero terminal value. Advance and spot shipments have the **same delivery time**;
there is no extra spot delay, advance discount, default premium or cooperation bonus.

The action alphabet has five codes for three countries. In offer stages, 0 means
pass; 1/2 offer 2/4 kt to the first other country in country order; 3/4 offer 2/4 kt
to the second. In acceptance stages, 0 declines all, 1 accepts the first partner,
2 accepts the second, and 3 accepts both; 4 is invalid. Masks enforce stock and
capacity feasibility. The code raises on invalid actions instead of clipping them.

Advance availability also creates an extra opportunity to choose a partner and
quantity. The experiment estimates this institutional package; it does not separately
identify information timing, commitment, and the number of negotiation opportunities.

## Observations and decentralized learning

Each country's 36-feature observation includes the four-stage indicator, its own
private binary forecast, a harvest-known indicator, public inventories/demand/normal
harvest, publicly revealed losses (zero before reveal), the full binding contract
matrix, proposals addressed to that country, and used export/import capacities.
Rice quantities are divided by 30 for numerical scaling. A legal-action mask is also
provided. Separate neural networks identify countries implicitly; country identity
is not another policy's private information. Agents receive no hidden scenario seed,
regime, other forecasts or future harvest through observations or pre-reveal masks.
The exact feature order is saved in every checkpoint and replay artifact.

Each country has its own actor and critic; training and action selection use only
that country's observation and national reward. A common Python runner coordinates
the simulation but never shares gradients, parameters, private forecasts or reward
targets between countries. A public ledger does not imply a centralized policy.

## Accounts, reward and regional welfare

With final served demand `served_i`, unmet demand is `u_i = demand_i - served_i`.
If `imports_i` and `exports_i` are delivered amounts, national net trading cost is

```
c_i = 1.0 * imports_i + 0.1 * imports_i - 1.0 * exports_i
loss_i = 10 * u_i + c_i
reward_i = -loss_i
```

Purchases, sale receipts and freight are saved separately; negative net cost means
net receipts. Initial procurement, production expenses, salvage and budget limits
are omitted. Since initial stocks and harvests are exogenous and equal across
treatments, any equal sunk costs would cancel in treatment differences. Omitting
future stock value is more consequential: this is a terminal-season game.

Regional welfare is measured separately as `-sum(loss_i)`. Internal purchase
payments cancel, so regional loss is `10 * sum(unmet) + 0.1 * total_shipments`.
No national policy receives that regional metric as a reward. RL divides national
rewards by 100 for optimizer scaling, without changing relative incentives.

The ledger checks `initial stock + realized harvest = inventory + in transit +
consumed` after every event in checked runs. Reserves equal signed-but-undispatched
obligations, never exceed warehouse inventory, and use capacity once. A ship cannot
appear from a forecast, from a rejected offer, or from an incoming ship that has not
arrived. All checked evaluation runs and traces audit these identities.

## Backward induction against a fixed partner

The two-country tests expose the incentives without a learning curve.

**A buyer at spot.** Seller A has 4 kt, buyer B has zero; both demand 2, and harvests
are zero. A's fixed policy offers 2 kt to B, then makes no other choice. At B's last
decision, declining costs `10 × 2 = 20`; accepting costs `2 × (1 + .1) = 2.2` and
eliminates its shortage. Accepting is the unique optimum. After dispatch and arrival,
both consume 2 kt; A receives 2, B pays 2.2, and regional freight is .2. The test
enumerates legal responses, checks the optimum and checks every account.

**A seller before uncertainty resolves.** A starts with 4 kt, demands 4, and harvests
either 0 or 4 kt with equal probability. A's fixed partner always accepts an advance
offer but declines all spot offers. Work backwards: no spot sale will be made; in
the high harvest state an advance sale causes no shortage; in the zero harvest state
it deprives A of domestic rice. A's expected loss is zero if it declines, `.5 × 20 -
2 = 8` if it promises 2 kt, and `.5 × 40 - 4 = 16` if it promises 4 kt. Declining is
optimal. The test enumerates both realizations and all three legal actions and
matches these answers exactly. This is a verification fixture, not an estimate of
the full three-country trained equilibrium.
