## Block 1 — Gap Analysis

**Current pool overview.** The benchmark has 6,560 sources across seven domains. Hourly and few-minute cadences dominate (3,780 combined), with daily next (1,358). Sub-minute is well-represented (779). The pool is overwhelmingly open-API (6,146) with only 326 live streams. Contamination risk is mostly low (4,245) or medium (2,099), with only 216 high-risk sources — a healthy sign.

**What's over-represented.** Web/cloud-ops is the largest domain (1,450 sources, 810 hosts), but a huge fraction are Misskey/Fediverse/PeerTube instances tracking post-arrival rates — these are weakly discriminating because many are near-identical in structure (hourly post counts with diurnal patterns). Nature is dominated by USGS water services (30% top-host share) and various ERDDAP/NOAA endpoints. Econ/finance is heavily crypto-exchange-centric (Kraken, Bitfinex, Bitvavo, OKX, etc.), which are sub-minute/hourly but well-represented and not irregular.

**What's thin or absent.** The precomputed gap analysis identifies seven deficit cells. The four **high-value** gaps are all in the **irregular/event-driven** cadence band:

1. **econ_fin/irregular** — only 1 source, target 3, deficit 2. Financial event streams (corporate disclosures, regulatory enforcement, market structure events) are almost entirely absent. Most econ/fin sources are regular-cadence price/indicator feeds.
2. **nature/irregular** — only 1 source, target 3, deficit 2. Despite extensive nature coverage, event-driven natural phenomena (avalanche bulletins, wildfire detections, geomagnetic storms) are mostly either already in rotation at regular cadences or were rejected in prior rounds.
3. **energy/irregular** — 2 sources, target 3, deficit 1. Grid disturbance/outage events are scarce; most energy sources are regular load/generation feeds.
4. **web_cloudops/irregular** — 2 sources, target 3, deficit 1. Internet outage/cyber event streams are mostly rejected or already wired.

The three lower-value gaps (nature/quarterly, sales/yearly, web_cloudops/quarterly) are slower than hourly and would need deliberate override justification; I'm deprioritizing them in favor of the four high-value irregular gaps.

**Ranked gaps by benchmark impact:**
1. econ_fin/irregular (deficit 2) — domain monoculture risk: without event-driven financial data, the benchmark can't test whether models handle irregular arrival processes in markets.
2. nature/irregular (deficit 2) — difficulty hole: event-driven natural phenomena (regime-switching, weather-dependent triggers) are exactly what separates strong from weak models.
3. energy/irregular (deficit 1) — contamination-resistant: grid disturbance events are obscure, regional, and unlikely in pretraining corpora.
4. web_cloudops/irregular (deficit 1) — frequency hole: irregular cyber/outage events are scarce across all benchmarks.

---

## Block 2 — Candidate Sources
