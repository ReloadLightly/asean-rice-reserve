# ASEAN Rice Reserve

How do autonomous governments learn to share risk when each controls its own rice reserves and faces an uncertain harvest?

This project will build a multi-agent reinforcement learning environment inspired by the ASEAN Plus Three Emergency Rice Reserve (APTERR). The first experiment asks whether voluntary, binding supply commitments made before an emergency reduce domestic rice shortages when countries can also negotiate after a harvest shock. A promise can secure rice for one partner while leaving less available for a second partner in greater need.

## First experiment

Country agents observe local stocks, forecasts and their own commitments. They choose whom to trade with, how much to offer and which offers to accept. Domestic shortages, receipts and costs determine each country's return. The regional outcome is measured separately.

Train policies under spot agreements alone and under spot agreements plus advance commitments. Evaluate both on the same unseen harvest sequences. Compare against national self-insurance, a tuned reserve-threshold policy and a regional planner. Report each country's unmet demand and cost alongside the regional totals. Trace one matched episode from the initial promises through the harvest shock to final delivery.

## Research foundations

- [APTERR programme rules for advance contracts and emergency agreements](https://apterr.org/how-we-work/apterr-programmes)
- [Japan–Philippines memorandum on the first Tier 1 programme](https://www.apterr.org/meeting/87-11-october-2018)
- [Mujahid and Kornher on ASEAN food reserves and the gains from regional risk pooling](https://doi.org/10.1007/978-3-319-28201-5_17)
- [ASEAN Food Security Information System commodity outlooks](https://www.aptfsis.org/publication/aco/)
