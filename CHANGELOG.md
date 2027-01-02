# Changelog — `alsi-gauntlet-public`

All notable changes to the ALSI Labs public benchmark specification, sealed evaluation artifacts, and integrity tooling are documented in this file.

## [4.6.0-p0] — 2027-01-01 (Security, Privacy & Hygiene Re-Seal)

### Security & Privacy Hygiene
- **Removed plaintext personal emails from integrity tests (`tests/test_release_integrity.py`):** Replaced literal personal email regexes with opaque SHA-256 digest checks (`BLOCKED_EMAIL_SHA256S`) plus a generic personal-domain blocklist, so personal addresses are blocked without ever appearing in source code.
- **Removed all workstation home paths across the entire repository (including `judge/`):** Replaced local workstation absolute path strings in `judge/gauntlet_protocol_spec.json` with portable relative identifiers (`alsi-baseline-v1`, `models/unitree_go2_rough_policy.onnx`, `models/unitree_g1_rough_policy.onnx`) and removed the `judge/` exemption from `tests/test_release_integrity.py`.
- **Standardized audit role metadata:** Replaced internal workflow handles in `judge/*.py`, `judge/gauntlet_protocol_spec.json`, `results/cert_*.json`, and `results/failure_autopsy_*.json` with neutral technical role identifiers (`automated_audit_verifier`, `independent_review_gate`, `locomotion_engineering_team`).
- **Redacted internal identifiers in legacy autopsy artifacts:** Removed an archived S3 bucket account ID from `results/failure_autopsy_gauntlet_p1b_r4.json` and an internal session token from `results/cert_p1b_e1e_vla_ood.json`.

### Transparent Lock Re-Seal (`v4.5.0 -> v4.6.0`)
Because sanitizing host-local path strings and internal role labels modifies bytes inside `judge/`, `judge/GAUNTLET_LOCK.sha256` was transparently re-sealed for `v4.6.0`. **Zero evaluation seeds, zero physics tolerances, zero ONNX SHA-256 expectations, zero episode counts, and zero scoring thresholds were altered.** Every legacy certificate in `results/cert_*.json` preserves the original `v4.5.0` hashes under `legacy_v45_gauntlet_lock_verified` alongside the re-sealed `v4.6.0` hashes in `gauntlet_lock_verified`.

| File (`judge/`) | Legacy `v4.5.0` SHA-256 | Re-Sealed `v4.6.0` SHA-256 |
| :--- | :--- | :--- |
| `gauntlet_protocol_spec.json` | `6c721e199617265ec077179ca8e98a2daff31eea08411a518c34fc693c1e1139` | `aafa81a9bae584472ca4f3bb11f6941bfa6088641726f1db20dd916dc28df1b8` |
| `make_strip.py` | `d1958b44c8ac2a1a317ef4f68aef3ef7cf8c9962ea77e769b32569910ff53a0b` | `059b71621272e338cddb2b216d47336a30af55902556181d5d33f8620ccfb1c9` |
| `certify_gauntlet.py` | `ce7a5b659f0f5688bb31fdeed4b13b00033237ed8c416a1d9a3c9d836621f7d4` | `e55f7f948cab545b281d6448e3fb931259a3bec768f452a26d50a60885d0a887` |
| `eval_p3_cross_engine_judge.py` | `3062ab2e2392d27dc9b76d39089b4d576f00bd347591d0373290de31355fc353` | `dc117a5a62b32cc49f01f5d519d9cabae008491b4332359618fd9571c9543902` |
| `eval_p2a_g1_getup_judge.py` | `eb25e7e2db34705a1e9c99a74b0114ae1cb9f31f17929b94c703d09feb2da354` | `6e7cf38386f1c563de70ccc42ebddbd0e47193af928e17b29e7c5895cecb4873` |
| `eval_p2b_g1_locomanip_judge.py` | `c9ca7c13f766f5ffdea666cee92c4384932fd1d2c90ee758e4497d8b334197df` | `114ae7b2a73c38e24472522409559ddc5d9552b35cdf20b1f024d0fb5e2c577a` |
| `eval_p1a_e1d_adversarial_judge.py` | `6b92b541a9c8d72dd580d3ab16c42d6ea1d8a14b9ee4a90add475fe006eac750` | `1199081c058e76e9f611b93f428918a5b7811b505e7f328582120fd452df4752` |
| `eval_p1b_e1e_vla_ood_judge.py` | `da292d99aca28913f5860c9544f3cc16a45955e2f073658843d4d7c911a73b73` | `4ef829be2f1c8242a6f876c4408c01bdca6d29df3c126162f7ff5dfedee26ded` |

## [4.5.0] — 2026-12-31
- Published ALSI APEX v4.5 artifacts, 500-episode perturbation stress tests, 28-cell multi-engine matrix, Technical Report PDF, and GitHub Actions CI (`verify-locks.yml`).
