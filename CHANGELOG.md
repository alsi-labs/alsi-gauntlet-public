# Changelog — `alsi-gauntlet-public`

All notable changes to the ALSI Labs public benchmark specification, sealed evaluation artifacts, and integrity tooling are documented in this file.

## [4.6.3] — 2027-01-02 (Physical SO-101 12V/7.4V Hardware Driver, RobotAdapterSpec & Plug-and-Play `alsi-certify` Action)

### Physical SO-101 Hardware Readiness (`hardware/so101/`) — TRL 4 Software Bridge
- **Real bimanual hardware driver (`deploy_s07_physical.py`):** Replaced the mock-only exit gate with `PhysicalSO101HardwareInterface`, `FeetechSTS3215ArmBus` (`scservo_sdk` protocol 0, IDs `1..6`, `--scan-servos`, `--assign-id`), `TriCameraUVCManager` (synchronized 3-camera OpenCV UVC capture at `32×40` CHW `/255.0`), and `STS3215Watchdog` (`12v_follower` default `10.2–13.4 V`, `55%` torque cap `≈ 1.60 N·m` matching `S07` simulation, `1800 mA`, `72 °C`, stall/timeout/E-Stop detection with immediate torque cut in `finally`, `--dry-run`, `--episodes 5`).
- **Unified observation space (`obs_dim = 11564`):** Resolved docstring/code mismatch (`3×3×32×40 + 36 + 8 = 11564`) with automated unit tests (`tests/test_so101_physical_driver.py`).
- **Voltage-safe protocol & calibration tooling:** Updated `SO101_PHYSICAL_PROTOCOL.md` for `12V 8A` assembled Followers vs. `7.4V` (`5V 6A`) assembled Leaders (including `lerobot-record` Day-1 visual contingency); added `calibrate_charuco_so101.py` (`< 0.5 px` reprojection gate + sim FOV/exposure alignment) and deterministic 50-episode pre-registration generator `generate_eval_plan_50ep.py`.

### Customer Integration Layer (`adapters/` & `.github/actions/alsi-certify/`)
- **`RobotAdapterSpec` (`adapters/robot_adapter_spec.schema.yaml`, `adapters/base_adapter.py`):** Standardized YAML + Python contract supporting `ONNX`, `TorchScript`, and `HTTP/VLA` policy clients while blocking privileged observations and non-permissive licenses.
- **Two tested end-to-end reference adapters (`tests/test_robot_adapter_spec.py`):**
  1. `adapters/examples/mujoco_menagerie_ur10e/` (`UR10eMuJoCoAdapter`, verified live in MuJoCo 4.2 physics with `m6_ur10e_assembly_v4.onnx`).
  2. `adapters/examples/ros2_bimanual_bridge/` (`ROS2ManipulatorAdapter`, verified live against a local HTTP VLA inference server over `/joint_states` and `/joint_trajectory_controller/joint_trajectory`).
- **Plug-and-play PR CI Action:** Expanded `.github/actions/alsi-certify/action.yml` across all 15 suites with `--compare-published` and Markdown `$GITHUB_STEP_SUMMARY` reporting, documented in `docs/GITHUB_ACTION_QUICKSTART.md`.
- **Release Seal:** Sealed `keys/RELEASE_MANIFEST_v4.6.3.sha256` with Ed25519 (`.sig`) and FreeTSA RFC 3161 (`.tsr`). Zero evaluation seeds, physics tolerances, or existing certificate scores were modified.

## [4.6.2] — 2027-01-02 (RFC 8785 JCS Cross-Language Signing, 9-Suite Push + Nightly 15-Suite CI, PyBullet Live Sandbox & Parquet Schema Lock)

### Cryptographic Canonicalization — RFC 8785 (JCS)
- **Migrated certificate signing & verification to RFC 8785 (JCS):** Implemented zero-dependency ECMAScript/RFC 8785 canonicalizer (`rfc8785_jcs.py`, byte-verified against official RFC 8785 Appendix B vectors, PyPI `rfc8785`, and 376 Node.js v24 floats) across `verify_cert.py`, `scripts/sign_certificates.py`, and live `https://certify.alsilabs.com`.
- **Schema bump (`v4.6.2`) & anti-downgrade domain separation:** Certificates now embed `"canonicalization": "RFC8785-JCS"` inside the signed payload under domain separator `ALSI-CERT-ED25519-JCS-V2:`, making `1.0` vs `1`, `-0.0` vs `0`, key ordering, and whitespace invariant across Python, Node.js, and Go. Legacy pre-JCS (`v4.6.0`/`v4.6.1`) certificates remain verifiable with an explicit `LEGACY_SCHEMA_WARNING`.
- **Cross-language verification tests:** Added `tests/test_rfc8785_jcs.py`, `tests/jcs_cross_lang/verify_jcs.mjs` (Node.js `node:crypto`), and `tests/jcs_cross_lang/verify_jcs.go` (Go `crypto/ed25519`) wired into GitHub Actions CI (`Python 3.12 + Node 22 + Go 1.23`). Re-signed all 40/40 repository certificates and sealed `keys/RELEASE_MANIFEST_v4.6.2.sha256` with Ed25519 (`.sig`) and FreeTSA RFC 3161 (`.tsr`).

### Expanded CI Coverage & Live Multi-Engine Demo
- **Push CI (`verify-locks.yml`):** Expanded `repro-physics-ci` from 5 → **9 suites per push** by adding manipulation and logistics suites **`S01` (P2B G1 Loco-Manip), `S05` (FR3+ORCA 5-Finger Tactile), `S06` (3-AGV Cell), and `S07` (SO-101 Multi-Task VLA)** alongside `S02, S03, S08, S09, S16` (`n=5`). Expanded `docker-repro-ci` (`alsi/gauntlet:4.6.2`) to verify `S03`, `S02`, and `S05`.
- **Nightly 15-Suite Workflow (`nightly-15-suites.yml`):** Scheduled daily job (`05:00 UTC` + manual dispatch) running all **15/15 ONNX suites × `n=50` = 750 episodes** in parallel and publishing a Wilson 95% CI comparison artifact against published certificates. Added live CI & Nightly badges to `README.md`.
- **Live Second Physics Engine on `https://certify.alsilabs.com`:** Added selectable `engine: "pybullet"` (`pybullet_3_x_featherstone`, Family 3 Bullet 3.x) for `m1-drone-6dof` on both `/api/v1/demo/certify` and `/api/v1/certify/upload`, preserving explicit `LIVE QUICK-CHECK DEMO (3–5 eps — NOT a statistical certification)` / `certification_level: "demo"` banners and documenting Design Partner Pilot paths for full `>=50–500` episode evaluations.

### Data Schema Normalization, Documentation & Residual Hygiene
- **Normalized Parquet schema (`7,850` rows):** Standardized PyBullet rows in `alsi_episodes_all_v46.parquet` and `pybullet_m1_drone_episodes.parquet` to snake_case (`Family3_Bullet` / `pybullet_3_x_featherstone`), documented all 11 columns in `docs/PARQUET_SCHEMA.md` + `docs/parquet_schema_spec.json`, and added automated schema validation (`tests/test_parquet_schema.py`).
- **Pilot & Investor Docs:** Published factual `docs/COMPETITIVE_LANDSCAPE.md` and upgraded `hardware/so101/SO101_PHYSICAL_PROTOCOL.md` + `SIM_VS_REAL_REPORT_TEMPLATE.md` with the complete TRL 5 RFC 8785 JCS + Ed25519 + RFC 3161 publication pipeline.
- **Residual field rename (`v4.6.1 -> v4.6.2`):** Renamed legacy key `co_auditor` → `reviewer_ref` in `judge/gauntlet_protocol_spec.json` (`sanitization_revision: "4.6.2"`). **Zero seeds, zero physics tolerances, zero ONNX expectations, and zero thresholds were altered.**

| File (`judge/`) | `v4.6.1` SHA-256 | Re-Sealed `v4.6.2` SHA-256 |
| :--- | :--- | :--- |
| `gauntlet_protocol_spec.json` | `2ab412b4f4d191508c8022fa08398590e2b168ccdc4cb1aeaee9a9c8903c5434` | `d3635edc92a03290d5dbf15c6c20fc722aa12f9416dc76a0ad3f2f969eaf322c` |

## [4.6.1] — 2027-01-02 (Live Ed25519, Full 15/15 Docker Reproducibility, 7,850 Parquet Sync & Clean History Purge)

### Cryptographic Verification & Live Certify Cloud
- **Live Ed25519 Signing on `https://certify.alsilabs.com`:** Both `POST /api/v1/demo/certify` and `POST /api/v1/certify/upload` now sign certificates live with `alsi-ed25519-17ca6f57b5eb0123` via GCP Secret Manager (zero private key in git or containers), retiring all legacy non-asymmetric SHA-256 seal labels and adding `certification_level: "demo"` + Unicode-NFC canonicalization spec.
- **Hardened `verify_cert.py`:** Enforces pinned official Ed25519 public key SHA-256 (`a71606d565aefc9c38a3ca0c4d2df6454950121f324afbd42a2b38b18358fafd`, overridable only with `--allow-unpinned-key`), strict 44-byte RFC 8410 SPKI DER OID validation in `compute_key_id()`, recursive Unicode NFC normalization, OpenSSL fallback `"Signature Verified Successfully"` stdout verification, live `certify.alsilabs.com` validation, and cryptographic RFC 3161 `.tsr` verification (`openssl ts -verify` using bundled FreeTSA CA/TSA certificates).

### Full 15/15 ONNX Suite Reproducibility & CI
- **Expanded `repro/run_suite.py` (`10 -> 15/15` ONNX suites):** Added open-licensed (`Apache-2.0 / MIT / BSD-3-Clause`) environments & MJCF scenes for **`S01` (P2B G1 Heavy Loco-Manip), `S02` (Unitree G1), `S03` (Unitree Go2), `S05` (FR3 + ORCA Hand v2), and `S06` (3-AGV Logistics Cell)** alongside `S07–S16`, plus `--compare-published` sampling-envelope validation.
- **Expanded GitHub Actions CI (`.github/workflows/verify-locks.yml`):** Added `S02` (Unitree G1) and `S03` (Unitree Go2) to `repro-physics-ci`, added live Certify Cloud Ed25519 endpoint verification, and added `docker-repro-ci` building `alsi/gauntlet:4.6.1` and executing real physics suites inside the container.

### Arithmetic, Standards & Documentation Reconciliation
- **Exact `7,850`-Row Parquet & 50-Ep PyBullet Sync:** Synchronized `PyBullet` (`50/50 PASS` on M1 Drone only; rest of fleet validated across 2 independent rigid-body physics families: `MuJoCo/Newton/SolverSteel` + `Genesis`) across `main`, Hugging Face Parquet (`6,000 + 400 + 1,400 + 50 = 7,850`), web, `/brief`, and `docs/ALSI_Labs_Technical_Report_v4.6.1_2026.pdf`.
- **Technical Report & Standards Precision:** Renamed Technical Report to `ALSI_Labs_Technical_Report_v4.6.1_2026.pdf`, separated single-proportion Wilson [2] (Eq. 1) from pairwise Newcombe-Wilson [3], clarified `2,000 nominal + 2,000 stress = 4,000 total`, documented the `347/350` legacy wave breakdown, disclosed reference CPU (`Intel Core 3 100U`, `< 0.50 ms` local vs `< 1.0 ms p95` portable cross-CPU target), standardized `ISO 25785-1 (Draft)`, and aligned UL 3115 language to *"aligned with published UL 3115 AI safety pillars (robustness, reliability, lifecycle traceability)"* (simulation pre-screening only).

### Transparent Sanitization Re-Seal (`v4.6.0 -> v4.6.1`)
Replaced legacy internal folder identifier (`alsi-baseline-v1`) in 3 `judge/` files and internal worker labels in `repro/judges/fleet_v4_protocol_spec.json`. **Zero seeds, zero physics tolerances, zero ONNX expectations, and zero thresholds were altered.**

| File (`judge/`) | `v4.6.0` SHA-256 | Re-Sealed `v4.6.1` SHA-256 |
| :--- | :--- | :--- |
| `gauntlet_protocol_spec.json` | `aafa81a9bae584472ca4f3bb11f6941bfa6088641726f1db20dd916dc28df1b8` | `2ab412b4f4d191508c8022fa08398590e2b168ccdc4cb1aeaee9a9c8903c5434` |
| `make_strip.py` | `059b71621272e338cddb2b216d47336a30af55902556181d5d33f8620ccfb1c9` | `a633f032599813925e5ed403d5fc10b700d2fb5bd9dbc33aff4a318dfc805233` |
| `eval_p3_cross_engine_judge.py` | `dc117a5a62b32cc49f01f5d519d9cabae008491b4332359618fd9571c9543902` | `7c8588db9dad35536c833678ac16beb2ca431f7ec7b741376ef4330c52845816` |

## [4.6.0] — 2027-01-01 (Security, Privacy & Hygiene Re-Seal)

### Security & Privacy Hygiene
- **Removed plaintext personal emails from integrity tests (`tests/test_release_integrity.py`):** Replaced literal personal email regexes with opaque SHA-256 digest checks (`BLOCKED_EMAIL_SHA256S`) plus a generic personal-domain blocklist, so personal addresses are blocked without ever appearing in source code.
- **Removed all workstation paths across the entire repository (including `judge/`):** Replaced local workstation absolute path strings in `judge/gauntlet_protocol_spec.json` with portable relative identifiers (`alsi-baseline-v1`, `models/unitree_go2_rough_policy.onnx`, `models/unitree_g1_rough_policy.onnx`) and removed the `judge/` exemption from `tests/test_release_integrity.py`.
- **Standardized audit role metadata:** Replaced internal workflow handles in `judge/*.py`, `judge/gauntlet_protocol_spec.json`, `results/cert_*.json`, and `results/failure_autopsy_*.json` with neutral technical role identifiers (`automated_audit_verifier`, `independent_review_gate`, `locomotion_engineering_team`).
- **Redacted internal identifiers in legacy autopsy artifacts:** Removed an archived S3 bucket account ID from `results/failure_autopsy_gauntlet_p1b_r4.json` and an internal session token from `results/cert_p1b_e1e_vla_ood.json`.

### Transparent Lock Re-Seal (`v4.5.0 -> v4.6.0`)
Because sanitizing host-local path strings and internal role labels modifies bytes inside `judge/`, `judge/GAUNTLET_LOCK.sha256` was transparently re-sealed for `v4.6.0`. **Zero evaluation seeds, zero physics tolerances, zero ONNX SHA-256 expectations, zero episode counts, and zero scoring thresholds were altered.**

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
