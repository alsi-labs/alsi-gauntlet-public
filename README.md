# ALSI Gauntlet Public (`v4.6.2`)

**Tamper-Evident Multi-Backend Physics Evaluation, Open-Weight Commercial VLA Benchmarking & Pre-Certification CI/CD for Robotics AI**

[![Verify Locks & Physics CI](https://github.com/alsi-labs/alsi-gauntlet-public/actions/workflows/verify-locks.yml/badge.svg)](https://github.com/alsi-labs/alsi-gauntlet-public/actions/workflows/verify-locks.yml)
[![Nightly 15-Suite Full Reproduction](https://github.com/alsi-labs/alsi-gauntlet-public/actions/workflows/nightly-15-suites.yml/badge.svg)](https://github.com/alsi-labs/alsi-gauntlet-public/actions/workflows/nightly-15-suites.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![TRL 4 Simulation](https://img.shields.io/badge/Maturity-TRL%204%20(Simulation--Validated)-0284c7.svg)](hardware/so101/SO101_PHYSICAL_PROTOCOL.md)
[![RFC 8785 JCS + Ed25519](https://img.shields.io/badge/Signatures-RFC%208785%20JCS%20%2B%20Ed25519-059669.svg)](keys/alsi-signing-key.pub)

**Entity:** ALSI Labs LLC (Columbus, Ohio · Ohio Charter `#5725287` · Member of NVIDIA Inception)  
**Web & Benchmarks:** [alsilabs.com](https://alsilabs.com) · [alsilabs.com/benchmarks](https://alsilabs.com/benchmarks)  
**Live RFC 8785 JCS + Ed25519 Quick-Check Sandbox (3–5 eps demo, MuJoCo + PyBullet M1):** [certify.alsilabs.com](https://certify.alsilabs.com)  
**Hugging Face Parquet Logs (`7,850` exact episodes) & ONNX Models:** [huggingface.co/alsi-labs](https://huggingface.co/alsi-labs)  
**Technical Report (`v4.6.1` PDF):** [docs/ALSI_Labs_Technical_Report_v4.6.1_2026.pdf](docs/ALSI_Labs_Technical_Report_v4.6.1_2026.pdf)  
**Design Partner Pilot & 25-min Intro Call:** [calendar.app.google/i2tR4Um6pQiYGqkz6](https://calendar.app.google/i2tR4Um6pQiYGqkz6) · `javier@alsilabs.com`

---

## Scope, Authorship & Honesty Disclosures

1. **Self-Evaluated & Openly Reproducible:** All benchmark scores in this repository are **self-evaluated by ALSI Labs LLC** using locked scripts, disjoint seed splits, pinned Docker environments reproducing **15/15 ONNX suites**, and open verification tools so external engineers can reproduce and challenge every number directly.
2. **Unified Pass Criterion (`15 / 16` Passed Threshold):** A suite passes our gate iff it achieves **>= 70.0% OOD task pass rate AND 100.0% real-physics compliance** (`neq = 0`, zero kinematic welds, zero teleports). Under this single criterion, **15 of 16 suites pass threshold** (`1,803/1,900 = 94.9%`, Wilson 95% CI `[93.8%, 95.8%]`), while **`S04` (Open-Weight Commercial VLA on monocular P1B)** scores **`10/50 (20.0%)`** nominal and is explicitly classified as **BELOW THRESHOLD**.
3. **Reference CPU & Portable SLA Disclosure:** Single-thread ONNX CPU latencies (`0.0061–0.2727 ms p95`, `< 0.50 ms`) were profiled on our reference **`Intel Core 3 100U`** host (`8` threads, `OMP_NUM_THREADS=1`, Linux x86_64). Because external virtualized x86_64 CPUs measured `0.66 ms p95` on `p2b_g1_locomanip_policy.onnx`, our portable cross-CPU real-time target is **`< 1.0 ms p95`**.
4. **Strict TRL 4 Classification:** Every simulated metric in this repository is strictly classified at **TRL 4 (simulation-validated)**. Advancing to TRL 5 requires executing our published 50-episode physical hardware protocol in [hardware/so101/SO101_PHYSICAL_PROTOCOL.md](hardware/so101/SO101_PHYSICAL_PROTOCOL.md).
5. **Cryptographic Scope Disclaimer:** SHA-256 hashes, **RFC 8785 (JCS)** canonicalized live & offline **Ed25519** signatures (`key_id: alsi-ed25519-17ca6f57b5eb0123`, pinned public key SHA-256 `a71606d565aefc9c38a3ca0c4d2df6454950121f324afbd42a2b38b18358fafd` in [`keys/alsi-signing-key.pub`](keys/alsi-signing-key.pub) and `https://alsilabs.com/.well-known/alsi-signing-key.pub`, verified identically across Python, Node.js, and Go), and verified RFC 3161 `.tsr` timestamps prove **integrity and authorship of the evaluation record only** (tamper-evident audit trail). They do **not** guarantee physical robot safety or constitute accredited third-party regulatory certification.

---

## 1-Command Reproducibility (15/15 ONNX Suites in Docker, Host CLI & Ed25519/TSR Verification)

### A. Verify All SHA-256 Locks, Pinned Ed25519 Signatures, RFC 3161 `.tsr` & Integrity Tests (`$0`, CPU)
```bash
make check
# Runs:
#   1. bash verify_locks.sh                                              (8/8 judge SHA-256 locks + hygiene)
#   2. python3 verify_cert.py --all                                      (40/40 RFC 8785 JCS + pinned Ed25519 certs)
#   3. python3 verify_cert.py --all --force-openssl                      (hardened OpenSSL fallback check)
#   4. python3 -m unittest discover -s tests -v                          (RFC 8785 JCS vectors, Python/Node/Go cross-lang, Parquet schema, tamper, SPKI OID & RFC 3161 .tsr tests)
```

Verify a **live RFC 8785 (JCS) + Ed25519 certificate** returned by `https://certify.alsilabs.com` (MuJoCo across all 15 robots, or selectable PyBullet Bullet 3.x on `m1-drone-6dof`):
```bash
curl -fsSL -X POST https://certify.alsilabs.com/api/v1/demo/certify \
  -H 'Content-Type: application/json' \
  -d '{"robot_id":"m1-drone-6dof","engine":"pybullet","n_episodes":3}' -o /tmp/live_cert.json
python3 verify_cert.py --pubkey-url https://alsilabs.com/.well-known/alsi-signing-key.pub /tmp/live_cert.json
node tests/jcs_cross_lang/verify_jcs.mjs --cert /tmp/live_cert.json --pubkey keys/alsi-signing-key.pub
```

### B. Reproduce All 15/15 Real MuJoCo + ONNX Suites Locally in Pinned Docker (`S01, S02, S03, S05, S06, S07–S16`)
```bash
docker build -t alsi/gauntlet:4.6.2 .
docker run --rm alsi/gauntlet:4.6.2 --suite S02 --seeds 0-4 --compare-published
docker run --rm alsi/gauntlet:4.6.2 --suite S03 --seeds 0-4 --compare-published
docker run --rm alsi/gauntlet:4.6.2 --suite S05 --seeds 0-4 --compare-published
docker run --rm alsi/gauntlet:4.6.2 --suite S07 --seeds 0-49 --compare-published
```
Or run directly on host Python 3.12 (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md) and [`repro/adapter_spec.example.yaml`](repro/adapter_spec.example.yaml)):
```bash
python3 -m repro.run_suite --suite S02 --seeds 0-4 --compare-published
```

### C. Reusable GitHub Action (`>= 50` Episodes in CI) & Nightly Full Suite
See [`.github/actions/alsi-certify/action.yml`](.github/actions/alsi-certify/action.yml), [`.github/workflows/verify-locks.yml`](.github/workflows/verify-locks.yml) (every push: Python/Node/Go RFC 8785 JCS + `repro-physics-ci` across **9 suites**: `S01, S02, S03, S05, S06, S07, S08, S09, S16` + `docker-repro-ci` across `S03, S02, S05`), and [`.github/workflows/nightly-15-suites.yml`](.github/workflows/nightly-15-suites.yml) (scheduled nightly **15/15 suites × `n=50` = 750 episodes** with Wilson 95% CI artifact).

---

## Complete 16-Suite Fleet Matrix (TRL 4 Simulation-Validated)

| ID | Platform / Embodiment | Simulated Pilot Sector | Sealed OOD (Wilson 95% CI) | Real Phys | CPU p95 (`Core 3 100U`, `OMP=1`) | Gate (`>=70%`) |
|---|---|---|---|---|---|---|
| `S01` | Unitree G1 (29-DoF Heavy Loco-Manip, P2B) | Humanoid Robotics | **175/200** (87.5% `[82.2, 91.4]`) | 200/200 | 0.2727 ms | **PASS** |
| `S02` | Unitree G1 (29-DoF Rough Locomotion) | Humanoid Robotics | **187/200** (93.5% `[89.2, 96.2]`) | 200/200 | 0.0171 ms | **PASS** |
| `S03` | Unitree Go2 (12-DoF Quadruped) | Industrial Inspection | **197/200** (98.5% `[95.7, 99.5]`) | 200/200 | 0.0248 ms | **PASS** |
| `S04` | ALOHA Bimanual (`P1B` Open-Weight VLA) | General Manipulation | **10/50** (20.0% `[11.2, 33.0]`) | 50/50 | GPU VLA | **BELOW GATE** |
| `S05` | Franka FR3 + ORCA Hand v2 (5-Finger Tactile) | Dexterous Manipulation | **90/100** (90.0% `[82.6, 94.5]`) | 100/100 | 0.0733 ms | **PASS** |
| `S06` | FR3 + ORCA Hand v2 3-AGV Logistics Cell | Warehouse Logistics | **93/100** (93.0% `[86.2, 96.6]`) | 100/100 | 0.1843 ms | **PASS** |
| `S07` | TheRobotStudio SO-101 Multi-Task VLA | Open-Hardware Manip. | **88/100** (88.0% `[80.2, 93.0]`) | 100/100 | 0.1016 ms | **PASS** |
| `S08` | M1 6-DOF Quadrotor Drone | Aerial Inspection | **100/100** (100.0% `[96.3, 100.0]`) | 100/100 | 0.0117 ms | **PASS** |
| `S09` | M2 dVRK Surgical Manipulator | Medical / Surgical | **100/100** (100.0% `[96.3, 100.0]`) | 100/100 | 0.0094 ms | **PASS** |
| `S10` | M3 Autonomous Mobility Vehicle | Autonomous Mobility | **100/100** (100.0% `[96.3, 100.0]`) | 100/100 | 0.0082 ms | **PASS** |
| `S11` | M4a 6-DOF Underwater ROV | Marine / Subsea | **95/100** (95.0% `[88.8, 97.8]`) | 100/100 | 0.0305 ms | **PASS** |
| `S12` | M4b Domestic LiDAR Mobile Robot | Domestic Service | **95/100** (95.0% `[88.8, 97.8]`) | 100/100 | 0.0524 ms | **PASS** |
| `S13` | M5 Precision Agro Harvester | Precision Agriculture | **94/100** (94.0% `[87.5, 97.2]`) | 100/100 | 0.0148 ms | **PASS** |
| `S14` | M6 UR10e Force-Compliant Assembly | Industrial Manufacturing | **90/100** (90.0% `[82.6, 94.5]`) | 100/100 | 0.0123 ms | **PASS** |
| `S15` | M7 Anti-Sway Industrial Tower Crane | Construction | **99/100** (99.0% `[94.5, 99.8]`) | 100/100 | 0.0061 ms | **PASS** |
| `S16` | M8 6-DoF Medical Exoskeleton | Healthcare Rehab | **200/200** (100.0% `[98.1, 100.0]`) | 200/200 | 0.0192 ms | **PASS** |
| **Agg.** | **15 Passed-Threshold ONNX Suites** | **9 Simulated Pilots** | **1,803/1,900 (94.9% `[93.8, 95.8]`)** | **1,900/1,900** | **0.006–0.273 ms (`<1.0 ms` SLA)** | **15 / 16** |

---

## Key Technical Documentation (`docs/` & `hardware/`)

- **[docs/STATISTICAL_METHODOLOGY.md](docs/STATISTICAL_METHODOLOGY.md)** & [`results/fortress_v45/STATISTICAL_RIGOR_AUDIT_v46.json`](results/fortress_v45/STATISTICAL_RIGOR_AUDIT_v46.json):
  - Power analysis, exact Wilson 95% CIs (single proportions) and Newcombe-Wilson hybrid CIs (pairwise differences), Holm-Bonferroni & Benjamini-Hochberg FDR multiple-testing audits, and single-training-seed disclosure (`s2026`).
  - `n=500` Simulated Perturbation Stress (`2,000` nominal + `2,000` stress = `4,000` champion episodes; `m=4` family): **4/4** v4→v4.5 gains on Unitree G1 and Go2 survive Holm-Bonferroni (`p_holm <= 0.0153`). P2B drops to `165/500 (33.0%)` under stress (`0/100` lag, `0/50` ice) and is disclosed verbatim.
  - `n=50` Open-Weight Commercial VLA (`m=21` family): **0/21** v4→v4.5 comparisons survive Holm-Bonferroni (`p_holm >= 0.308`) or BH-FDR (`q_bh >= 0.130`). All `n=50` multiplicative headlines from earlier drafts are explicitly retired.
- **[docs/MULTI_ENGINE_HONESTY_AND_AUTOPSY.md](docs/MULTI_ENGINE_HONESTY_AND_AUTOPSY.md)**:
  - Explicit separation of **4 backends across 2 independent rigid-body physics families** (Family 1: `MuJoCo 4.2`, `NVIDIA Newton MJWarp`, `Skild SolverSteel` [`SolverMuJoCo` lineage]; Family 2: `Genesis 1.7` Taichi CUDA) + complete 28-cell matrix (`20/28` zero-shot passes + full root-cause autopsy of all 8 failing cells).
  - Genuine **3rd independent physics family CPU validation (M1 Drone only)**: [`repro/pybullet_adapter_prototype.py`](repro/pybullet_adapter_prototype.py) (Bullet 3.x Featherstone LCP) executing frozen `m1_drone_v4_apex.onnx` for **50/50 PASS** (`100.0%`, Wilson 95% CI `[92.9%, 100.0%]`, `p50 = 0.0106 ms`); the rest of the fleet remains validated across 2 independent physics families.
- **[docs/STANDARDS_MAPPING.md](docs/STANDARDS_MAPPING.md)**:
  - Simulation pre-screening aligned with published **UL 3115 AI safety pillars** (robustness, reliability, lifecycle traceability), `ISO 10218-1/-2`, `ISO/TS 15066`, and `ISO 25785-1 (Draft)`, alongside explicit non-coverage boundaries (electrical/EMC safety, functional safety PL d / SIL 2, accredited NRTL sign-off).
- **[docs/VLA_BENCHMARK_PROTOCOL.md](docs/VLA_BENCHMARK_PROTOCOL.md)**:
  - Neutral technical specification for the **Open-Weight Commercial VLA Benchmark** (`NVIDIA Isaac-GR00T N1.7-3B`, `Physical Intelligence pi0.5`, `Open-X-Humanoid XR-1`, `HuggingFace LeRobot SmolVLA`, and compact specialist `ACT-Tactile`, 100% Apache-2.0).
- **[docs/COMPETITIVE_LANDSCAPE.md](docs/COMPETITIVE_LANDSCAPE.md)**:
  - Strictly factual, sourced side-by-side comparison across ALSI Labs, SafeWorld, UL Solutions (`UL 3115`), NVIDIA Isaac Lab/Isaac Sim, Applied Intuition, and Duality AI (Falcon).
- **[docs/PARQUET_SCHEMA.md](docs/PARQUET_SCHEMA.md)** & [`docs/parquet_schema_spec.json`](docs/parquet_schema_spec.json):
  - Machine-checked 11-column Parquet schema specification covering all **7,850** episode rows (`Family1_SolverMuJoCo`, `Family2_TaichiImpulse`, `Family3_Bullet` with `pybullet_3_x_featherstone`).
- **[hardware/so101/SO101_PHYSICAL_PROTOCOL.md](hardware/so101/SO101_PHYSICAL_PROTOCOL.md)**:
  - Complete physical hardware TRL 5 publication protocol (5-min calibration, 50-episode physical protocol, `F1–F6` failure taxonomy, uncut 1080p video rules, RFC 8785 JCS + Ed25519 + RFC 3161 signing/sealing commands, [`deploy_s07_physical.py`](hardware/so101/deploy_s07_physical.py), and [`SIM_VS_REAL_REPORT_TEMPLATE.md`](hardware/so101/SIM_VS_REAL_REPORT_TEMPLATE.md)).

---

## Commercial IP Hygiene & Licensing

Every repository integrated into ALSI APEX v4.6.2 is audited to commercially permissive open licenses (`MIT`, `Apache-2.0`, `BSD-3-Clause`). Repositories carrying `GPL-3.0` or non-commercial (`CC-BY-NC`) licenses are strictly excluded from commercial pipelines.

- Repository code & documentation: **MIT License** ([LICENSE](LICENSE))
- Contact & Design Partner Pilot inquiries: `javier@alsilabs.com` · [Book 25-min Intro](https://calendar.app.google/i2tR4Um6pQiYGqkz6)
