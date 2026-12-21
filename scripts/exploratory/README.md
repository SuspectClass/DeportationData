# Exploratory aircraft-tracking scripts (experimental, not maintained)

Saved from the Willow Run aircraft-tracking work so it need not be repeated. Results and why they fell short are in Appendix A of the Willow Run Data and Methods Guide; next steps are in Appendix B. **None of these scripts produced a publishable finding.** They are research scratch code: not tested, not formatted, and several have absolute paths from the original scratch folder (`/private/tmp/claude-501/.../scratchpad`) that must be edited before use. Run Python with `-I` and DuckDB (with `httpfs`) for the Parquet scripts.

Inputs they expect: the FAA registry files (`MASTER.txt`, `ACFTREF.txt`), the HRF route-segment CSV in `data/yip/`, and `transfer_times.csv` (Michigan to out-of-state transfers with `from_fac, to_fac, to_state, bo, bi, day`, built from the detention data; not saved here because it is person-level).

| Script | Purpose | Appendix A item |
| --- | --- | --- |
| `tracking_match.py`, `tracking_match2.py` | Candidate matcher by owner and city; aircraft rotations | 1 |
| `tracking_times.py` | Builds Michigan to far-state transfer times | 6 |
| `tracking_lag.py` | Book-out to takeoff lag on batch days, **hand-picked owner list (circular)** | 3 |
| `tracking_lag2.py` | Same for days with 8+ transfers, for the hold-out test; hand-picked owner list | 4 |
| `tracking_lag4.py` | Owner-free version: every airliner-class aircraft (40+ seats) near KYIP | 5 |
| `tracking_why.py` | Which airliners were present on test days with no matching aircraft | 4 |
| `tracking_nofl.py` | Aircraft at KYIP on the three batch days with no listed flight | 2 |
| `adsblol_*.py` | Early adsb.lol / Parquet probes: recall, origin, fairness checks, file walking | 1, 7 |

The hold-out analysis itself (training fit, test classification, shuffle baseline) was run inline and is described in Appendix A item 4; it is not a saved script.
