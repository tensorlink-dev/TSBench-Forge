## Block 1 — Gap Analysis

The current pool is large (6,560 sources) but the coverage matrix reveals clear structural weaknesses in the **irregular/event-driven** cadence band — the highest-value cells because they are both scarce and contamination-resistant.

**Over-represented:** Hourly and few-minute cadences dominate (3,780 sources combined). The web_cloudops domain is heavily saturated with Fediverse/Misskey/Peertube instances providing near-identical hourly activity counts — these are weak discriminators. The nature domain is concentrated on USGS water services (30% top-host share) and NOAA weather feeds. Econ/finance is dominated by crypto exchange tickers (Kraken, Bitfinex, Bitvavo, etc.) which are regular-price series, not event-driven.

**Under-represented — ranked gaps:**

1. **econ_fin/irregular (deficit 2, high-value):** Only one source exists (www.sec.gov irregular filings). The entire domain of corporate action events, IPO calendars, and non-US market events is absent. This is a high-value gap because financial event timing is genuinely irregular and difficult to forecast.

2. **nature/irregular (deficit 2, high-value):** Only one source exists (geofon.gfz.de seismic events). Ecological event data — phenological observations, wildlife mortality events — is entirely missing. These are contamination-proof (no TSFM pretrains on wildlife disease outbreaks) and genuinely irregular.

3. **energy/irregular (deficit 1, high-value):** Only two sources exist (Nordpool irregular, AEMO WA irregular). Grid disturbance and power outage event streams from non-US/EU operators are absent. Regional grid operators in South America and other areas are unlikely to be in any pretraining corpus.

4. **web_cloudops/irregular (deficit 1, high-value):** Only two sources exist (cvedb.shodan.io, api.ransomware.live). The gap can be filled with a status-page incident feed from a major AI/cloud platform — these are live, future-generating, and not in any pretraining set.

The lower-priority gaps (nature/quarterly, sales/yearly, web_cloudops/quarterly) are slower than hourly and not targeted here per the wire-step constraint.

---

## Block 2 — Candidate Sources
