# Sources and the boundary of the model

Sources were read on 28 November 2026. This is an institutional experiment in a synthetic reserve-scale economy, not an estimate of present-day ASEAN shortages or an operational APTERR simulator. The model's binding settlement is an experimental assumption.

## Institutional evidence

The [APTERR programme rules](https://apterr.org/how-we-work/apterr-programmes) distinguish Tier 1 bilateral advance arrangements for anticipated emergencies from Tier 2 agreements negotiated when an unanticipated emergency occurs. Tier 1 specifies rice quantity, grade, pricing method, payment and delivery terms; its delivery price follows the prevailing international market. Tier 2 also requires bilateral agreement and can use cash, loans or grants. Tier 3 humanitarian stockpiles are a different mechanism and are outside this experiment.

The README's [Japan–Philippines link](https://www.apterr.org/meeting/87-11-october-2018) is APTERR's report of the first Tier 1 memorandum, signed and commenced on 11 October 2018. It establishes that this bilateral instrument existed, but does not publish the signed memorandum or its detailed terms. We therefore do not infer delivery lags, penalties, enforceability or contract volumes from that report. The [preparatory meeting report](https://www.apterr.org/meeting/67-meeting-on-an-experimental-tier-1-implementation) confirms that specifications, pricing, delivery and payment were subjects of mutual negotiation. Japan's [MAFF rice briefing, printed page 167](https://www.maff.go.jp/j/council/seisaku/syokuryo/251031/attach/pdf/1031-7.pdf) separately reports a 10,000-tonne memorandum. That volume is context, not a model input.

The [2011 APTERR Agreement](https://bo.dsaj.gov.mo/bo/ii/2013/34/aviso29.asp), Article I and Attachment 1, defines earmarks and lists the national quantities used below. Article IV makes earmarking voluntary and subject to review. These earmarks are not a dataset of actual current warehouse inventories. The [agreement summary](https://cil.nus.edu.sg/databasecil/2011-asean-plus-three-emergency-rice-reserve-agreement-3/) documents consultation and negotiation for disputes; it provides no justification for assuming automatic perfect enforcement.

## Why replace free-flow pooling with autonomous decisions?

[Mujahid and Kornher (2016), §17.4.1, equations 17.1–17.2 and Table 17.5](https://doi.org/10.1007/978-3-319-28201-5_17) pool supply under free movement between countries. They use USDA PSD production-plus-imports data for 1980–2014, shortfalls around a trend, a 3% permitted supply shortfall, and two months of consumption. Their roughly 44% reduction is in **required buffer stocks**, from 1,403,717 to 787,535 tonnes, with national contributions allocated by consumption shares. It is not a measured shortage reduction from advance contracts. The chapter also describes nationally controlled earmarks and dependence on political commitment without sanctions. Our question is whether self-interested agreement choices realize pooling benefits when rice must be explicitly promised and delivered. The 44% figure is neither a calibration target nor a pass criterion.

## Numerical inputs and assumptions

[country_inputs.json](../data/country_inputs.json) records the source, units, conversion and provenance. One kilotonne (kt) is exactly 1,000 metric tonnes; the code uses rice quantities throughout, without converting paddy into milled rice.

| Country | Sourced earmark, metric tonnes | Assumed available stock, kt | Synthetic normal harvest, kt | Synthetic seasonal demand, kt |
|---|---:|---:|---:|---:|
| Indonesia | 12,000 | 12 | 12 | 22 |
| Philippines | 12,000 | 12 | 12 | 23 |
| Thailand | 15,000 | 15 | 12 | 24 |

The first numeric column comes from Attachment 1; the second assumes availability of that entire quantity. The remaining columns are chosen to give unequal small surpluses in normal seasons. They are not scaled national production or consumption observations. The country names identify the earmark source and do not validate the synthetic economic roles assigned to them.

All harvest losses, shock correlations, forecast accuracy, demands, utility weights, prices, transport charges and capacities, discrete quantities, negotiation rounds, delivery timing, reserve locking, and compulsory settlement after voluntary acceptance are experimental choices. Their exact implementation and values are documented in the README and configuration. Neither source claims nor the Japan–Philippines agreement establish them. Both treatments share these choices; advance agreement availability is the treatment.

The [AFSIS commodity-outlook page](https://www.aptfsis.org/publication/aco/) describes supply-demand balances and forecasts. No AFSIS production or use series is silently inserted into this reserve-scale model: such a calibration would need a consistent rice basis, geographic coverage and seasonal conversion. Future empirically calibrated experiments should document those transformations before replacing these synthetic inputs.
