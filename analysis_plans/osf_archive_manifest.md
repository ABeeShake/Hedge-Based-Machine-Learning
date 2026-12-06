# OSF archive manifest (28 November 2026)

- **Repository:** https://github.com/ABeeShake/Hedge-Based-Machine-Learning (`main`)
- **Purpose:** to record, with an independent OSF timestamp, what the replication analysis fixed and when, and to register the post-review analysis plan before any of its analyses are run.
- **Caution:** git commit dates are set by the committer. The OSF timestamp is the independent evidence.

## Commits referenced in the manuscript

| Commit (full hash) | Commit date | What it fixes |
|---|---|---|
| `639c6baefc42cbfc7bd4b14db3704b0362adea56` | 2026-11-18T11:15:08-08:00 | Inclusion rule (≥ 288 scored targets), burn-in, 5-min grid, ±1 mg/dL margin (`ExpMethods/globals.py`) |
| `03783a64e065a0cb983626931373e213e1e39aeb` | 2026-11-24T10:45:01-08:00 | External-analysis code lock: equivalence estimand, bootstrap TOST, hypoglycemia metrics |
| `94eb489212f5d52995f78679f3adeb292c91816b` | 2026-11-25T17:36:19-08:00 | Hall 2018 and Dubosson data added |
| `5c1c6cf7993b4ecca7737dbff860ee1109811b5a` | 2026-11-27T15:20:32-08:00 | T1D replication code (checksums, preprocessing, pooled estimand, verdict rule), committed **before** any replication forecasts were run |
| `d3ec1b136caea400e5c5723114e8ca4b34f1ec95` | 2026-11-28T10:41:22-08:00 | T1D replication results |
| `893f0c3acf9e24d5a16750a15fef33e2f840d255` | 2026-11-28T10:47:35-08:00 | Replication plan document committed (**after** the results) |

## Files and SHA-256 checksums

| File | SHA-256 | Note |
|---|---|---|
| `reviews/preregistration_T1D_replication.md` as committed in `893f0c3` | `3db98523623e4f4683570ee6758d3fb055140e8b9d6b0bc6677b41e043340bfc` | Plan text as written on 27 Nov 2026 |
| `analysis_plans/preregistration_T1D_replication.md` (current) | `3e016cb419f92d1d19493b8b4f27fea42497d9a86447ca844e5668cd4c44df92` | Same plan, with two deviation entries appended (late commit; move out of `reviews/`) |
| `analysis_plans/replication_commitment_evidence_map.md` | `ac92861532c85724e896e25dc937d23c8f428c0843f36e5b2033ea1f002ddc11` | Maps each commitment to its earliest commit |
| `analysis_plans/post_review_analysis_plan_2026-11-28.md` (OSF registration snapshot, commit `0d140f8`) | `4033126671ef5b6a51ae0c3b164cad8e62e61d3a50912080b84e5221ca6630d2` | Post-review plan as registered on OSF (`doi:10.17605/OSF.IO/E4FQM`) before any analysis ran |
| `analysis_plans/post_review_analysis_plan_2026-11-28.md` (current, with Section 12 deviations) | `3dddd8e7d551d1c635266e26dd7b3d0179e996712a39686d9286d9213e261fb2` | Same plan with dated Section 12 implementation details and 30 Nov / 5 Dec / 6 Dec 2026 deviation entries appended |

**To check:**
- Each file's hash: `sha256sum <file>`.
- The file inside a commit: `git show <commit>:<path> | sha256sum`.
