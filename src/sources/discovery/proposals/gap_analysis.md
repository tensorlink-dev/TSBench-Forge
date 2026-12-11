## Block 1 — Gap Analysis

The current pool is large (6,560 sources) but heavily concentrated in regular-cadence data. The coverage summary makes the gaps clear: **all four high-value deficit cells are in the "irregular" cadence band** — event-driven time series that are both scarce and contamination-resistant (future events can't have been pretrained on).

**Ranked gaps:**

1. **econ_fin/irregular** (have 1, target 3, deficit 2) — Only one irregular econ/fin source exists. Corporate actions, IPO events, and economic calendar releases are entirely missing. These are genuinely hard to forecast (irregular timing, magnitude variation, regime dependence) and are unlikely to be in TSFM pretraining corpora because they require licensed API access.

2. **nature/irregular** (have 1, target 3, deficit 2) — Despite 1,247 nature sources, only one is irregular. Severe weather alert events from independent providers are absent. These are event-driven (alert issuance is irregular), multi-dimensional (severity, duration, area), and hard to predict.

3. **energy/irregular** (have 2, target 3, deficit 1) — Most grid operators and outage sources are already covered or rejected. The gap is for a novel energy event source — ideally from a less-covered region or a non-traditional energy event type.

4. **web_cloudops/irregular** (have 2, target 3, deficit 1) — Cybersecurity and internet infrastructure event feeds are well-covered in the reject list. The remaining gap needs a genuinely novel source of internet-infrastructure events.

**Over-representation:** web_cloudops (1,450 sources, mostly hourly Fediverse/Misskey/PeerTube instances), nature (1,247, dominated by USGS water services and weather stations), and econ_fin (918, dominated by crypto exchange tickers). The pool is broad but shallow in event-driven data.

**Contamination posture:** 4,245 sources are low-risk, which is good. But the 216 high-risk sources and 2,099 medium-risk ones mean the pool still has exposure. All proposed sources are licensed (API-key-gated), which provides structural protection against pretraining contamination.

---

## Block 2 — Candidate Sources
