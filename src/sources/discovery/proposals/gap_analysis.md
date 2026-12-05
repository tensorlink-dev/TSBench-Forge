## Block 1 — Gap Analysis

**Current pool overview.** The registry is large (6,560 sources) but highly skewed. Web/cloudops dominates with 1,450 entries — but the vast majority are Misskey, Lemmy, and PeerTube instances measuring essentially the same signal (social-media post arrival rates), so effective diversity is far lower than the raw count. Nature (1,247), econ_fin (918), and healthcare (891) are well-populated but lean heavily on a few large hosts (USGS water services, Kraken, FMI, FDA). Energy (808) and transport (680) are moderate. Sales (566) is the thinnest major domain.

**Cadence distribution.** Hourly (2,003) and few-minute (1,777) dominate. Half-hourly is surprisingly thin at only 113 sources. The critical gap is **irregular/event-driven** at just 16 sources across all domains — far below the target of 3 per high-value cell.

**Contamination profile.** 4,245 sources are low-risk, which is healthy. The 216 high-risk sources are a small fraction. However, many of the most well-known APIs (EIA, ECB, USGS, NOAA, major crypto exchanges) are public and long-established, making them plausible pretraining material. The benchmark's strongest protection comes from live/future feeds and obscure regional sources.

**Ranked gaps:**

1. **Irregular/event-driven cells (all high-value).** econ_fin/irregular needs +2, nature/irregular needs +2, energy/irregular needs +1, web_cloudops/irregular needs +1. These are the top priority: event streams are scarce, contamination-resistant by construction (future events can't be memorized), and few benchmarks cover them at all.

2. **Half-hourly band thinness.** Only 113 sources — an order of magnitude below other sub-hourly bands. Not flagged as a gap cell but worth noting.

3. **Web/cloudops monoculture.** 1,450 sources but dominated by hundreds of near-identical Fediverse instances. Effective diversity is much lower than the count suggests.

4. **Difficulty holes.** Many nature and energy sources are trivially periodic (diurnal temperature cycles, daily load curves). The irregular event streams I propose below inherently avoid this problem — event arrival times and magnitudes are unpredictable.

## Block 2 — Candidate Sources
