# ALSI Labs — Cryptographically Locked Sim2Real Benchmarks (ALSI APEX v4.5)

[![Official Website](https://img.shields.io/badge/Website-alsilabs.com-0ea5e9)](https://alsilabs.com)
[![ALSI Certify Cloud](https://img.shields.io/badge/Live%20Portal-BYO%20ONNX%20Sandbox-10b981)](https://certify.alsilabs.com)
[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-17%20ONNX%20Policies-f59e0b)](https://huggingface.co/alsi-labs/alsi-fleet-v45-onnx)
[![Hugging Face Dataset](https://img.shields.io/badge/HF%20Dataset-APEX%20v4.5%20MIT-f59e0b)](https://huggingface.co/datasets/alsi-labs/alsi-apex-v45-benchmark)
[![Protocol Locks](https://img.shields.io/badge/SHA--256%20Locks-60%20Verified-brightgreen)](#reproducible-cryptographic-verification)
[![TRL Ceiling](https://img.shields.io/badge/Sim%20Ceiling-TRL%204.0-blue)](#radical-honesty--scope)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

Official open-audit benchmark repository of **[ALSI Labs LLC](https://alsilabs.com)** (Columbus, Ohio &middot; Ohio Charter #5725287 &middot; NVIDIA Inception Program Member &middot; [Technical Report PDF](docs/ALSI_Labs_Technical_Report_v45_2026.pdf) &middot; [ALSI Certify Cloud](https://certify.alsilabs.com) &middot; [Hugging Face Org](https://huggingface.co/alsi-labs) &middot; [Investor Room](https://alsilabs.com/investors)).

This repository publishes tamper-evident, SHA-256-locked evaluation certificates, visual audit strips, and reproducibility scripts spanning **16/16 certified suites**, **14 commercial robotic platforms**, **9 engineering industries**, and **4 independent physics engines** (`MuJoCo 4.2`, `Genesis 1.7`, `NVIDIA Newton / MuJoCo-Warp`, and `Skild AI SolverSteel`) under **100% commercially permissive open licenses (`MIT`, `Apache-2.0`, `BSD-3-Clause`)**.

Every evaluation harness and disjoint unseen seed set is sealed with SHA-256 *before* policy training. Zero kinematic welds (`neq=0`), zero teleports, zero privileged object poses to the actor, and zero score masking are enforced across every wave.

---

## 1. ALSI APEX v4.5 & Fleet Apex v4 Headline Results (`16/16` Suites Certified)

- **Control & Dexterous Fleet Aggregate (15 ONNX Suites):** **`1,803 / 1,900` &mdash; 94.9% (Wilson 95% CI: 93.8%-95.8%)** | **`1,900/1,900` Real Physics** (`neq=0`) | Single-thread CPU ONNX latency **`0.0061 ms` to `0.2727 ms` p95** (`OMP_NUM_THREADS=1`, target `< 0.50 ms`).
- **Unitree G1 29-DoF Heavy Loco-Manipulation (`S01 / P2B` Breakthrough):** **`43/50 (86.0%, 95% CI: 73.8%-93.0%)`** on the exact untouched Gauntlet v2 sealed judge (**`21.5x`** over the original `2/50` baseline, `50/50` real physics) and **`175/200 (87.5%, 95% CI: 82.2%-91.4%)`** across 200 MuJoCo 4.2 OOD episodes (`1.0-4.0 kg` payloads + `40-70 N` lateral carry pushes).
- **Quad-Engine Zero-Shot Portability:** Identical frozen ONNX policy (`obs0_diff = 0.0`) verified **`40/40 (100.0%)`** on Unitree G1 across all 4 physics engines (`MuJoCo 4.2`, `Genesis 1.7`, `NVIDIA Newton MJWarp`, `Skild SolverSteel`) and **`30/30 (100.0%)`** on Unitree Go2 across `MuJoCo 4.2`, `Genesis 1.7`, and `Skild SolverSteel` (transparently disclosing Go2's real `0/10` sphere-foot contact flip in Newton 1.10 MJWarp).
- **ALSI Arena VLA: US vs. China (100% Apache-2.0 / MIT Open Weights):**
  - **`P1B` Open-Vocab + Adversarial Distractors (50 Sealed + 50 DR):** US **`NVIDIA GR00T-N1.7-3B`** sets a new record at **`20.0% (10/50)`** nominal and **`22.0% (11/50)`** DR with **`0.0%` distractor lifts** (`100/100` real physics); Open **`LeRobot SmolVLA`** reaches **`14.0% (7/50)`** native; China **`XR-1`** (`4.0%`) and US **`pi0.5`** (`4.0%` / `2.0%` DR) confirm the monocular overhead mid-air handover bottleneck.
  - **`V3_DEX` 5-Finger Tactile Manipulation (50 Sealed + 50 DR):** China **`Open-X-Humanoid XR-1`** wins nominal at **`60.0% (30/50)`** (`p50=0.9 ms`), US **`Physical Intelligence pi0.5`** wins DR stress at **`58.0% (29/50)`**, and compact specialist **`LeRobot ACT-Tactile`** leads overall at **`92.0% (46/50)`** (`p < 0.05`, Newcombe-Wilson).
- **5-Finger Tactile & Open Hardware (`S05`-`S07`):** `FR3 + ORCA Hand v2` in-hand tactile **`90/100 (90.0%)`** (`6x8x8` contact arrays, zero privileged pose, `p95=0.0733 ms`); 30-DOF Multi-Parcel 3-AGV Cell **`93/100 (93.0%)`** (`100/100` zero AGV collisions); `SO-101` Multi-Task Language VLA **`88/100 (88.0%)`** (`0.0 cm` distractor displacement, TRL-6-ready software bridge verified in uncut 1080p dry-runs; physical HIL pending).
- **9-Industry Multisector Fleet (`S08`-`S16`):** **`973/1,000 (97.3%)`** across 9 engineering sectors, led by `M8` 6-DoF Medical Exoskeleton **`200/200 (100.0%)`** and `M2` dVRK Surgical RCM **`100/100 (100.0%, 0 organ hits)`**.

### APEX v4.5 Fortress — Independently Certified Additions

- **ICRA/CoRL-Grade 500-Episode OOD & Real-World Torture Test (independently certified, seeds `[100001..104000]`):** `4,000` sealed champion episodes (`6,000` including v4 baselines on identical seeds): nominal **`1,862/2,000 (93.1%)`** and torture **`1,405/2,000 (70.2%)`** across Unitree G1, Unitree Go2, P2B Loco-Manip and SO-101 (`3999/4000` physics-clean; one G1 fall episode with a 7.64 cm terrain-impact penetration is disclosed). Torture-DR fine-tuning: **Unitree G1** nominal `80.4% -> 95.2%`, torture `46.0% -> 73.2%`; **Unitree Go2** nominal `98.6% -> 100.0%`, torture `73.8% -> 89.2%` (all `p < 0.05`). **Honest frontier:** the P2B heavy loco-manipulation champion keeps `86.4%` nominal but only `33.0%` under torture (`0/100` under stochastic 20-60 ms latency, `0/50` on ice).
- **Expanded 7x4 Multi-Engine Matrix (independently certified, zero weight edits):** `28` cells = **`20` zero-shot passes**, `4` kinematic-contact-parity cells and `4` disclosed engine-physics limitations (FR3 + ORCA tactile transfer beyond MuJoCo; Go2 sphere-foot inversion in Newton MJWarp).
- **ALSI Certify Cloud (independently certified live deployment + BYO-ONNX Sandbox v4.5.1):** `https://certify.alsilabs.com` — `118` catalogued embodiments, `15` executable live + **Bring Your Own `.ONNX` upload (`POST /api/v1/certify/upload`)** in RAM-only sandbox (`<= 10 MiB`, `OMP=1`), per-IP `429` rate limiting, `413` payload limiting, strict CSP/CORS and verified `tamper_caught`.
- **Hugging Face Open Releases (`alsi-labs`):** 17 verified real `.onnx` weights + `SHA256SUMS.txt` + 10-second CPU verifier at [`alsi-labs/alsi-fleet-v45-onnx`](https://huggingface.co/alsi-labs/alsi-fleet-v45-onnx) (`Apache-2.0`) and sealed benchmark dataset at [`alsi-labs/alsi-apex-v45-benchmark`](https://huggingface.co/datasets/alsi-labs/alsi-apex-v45-benchmark) (`MIT`).
- **SO-101 Camera-Ready (TRL-6) Kit:** uncut 1080p dry-run (`180` frames), `6/6` unit tests, STS3215 watchdog and E-stop verified (software path; physical bench execution is the next gate).
- **ALSI Arena VLA Extreme Visual DR (independently certified, `1,450` new sealed episodes, `28` evaluations + SmolVLA judge-50, `0` discrepancies):** On 5-finger tactile `V3_DEX`, US **GR00T-N1.7-3B** jumps **`8.0% -> 26.0% (13/50, 3.25x, p < 0.05)`** nominal and **`2.0% -> 10.0% (5x)`** DR stress; China **XR-1** jumps **`22.0% -> 46.0% (23/50, +24.0 pp, 2.09x, p < 0.05)`** under Extreme Visual DR (honest nominal trade-off `60.0% -> 34.0%`); US **pi0.5** leads Extreme Visual DR overall (**`72.0%` v4 / `66.0%` v4.5**) and ties its **`58.0%`** DR-stress record (`591/600 = 98.5%` phys_ok; 9 multi-finger extreme-DR penetrations auto-disqualified). On monocular `P1B` (**`800/800 = 100.0%` phys_ok**), US **pi0.5** climbs **`2.0% -> 10.0% (5/50, 5x)`** under Extreme Visual DR (new P1B Extreme-DR leader; nominal `4.0% -> 8.0%`, `0.0%` dlift) and US **GR00T-N1.7-3B** rises **`2.0% -> 6.0% (3x)`** (honest nominal trade-off `20.0% -> 14.0%`), while compact 450M **SmolVLA** scores `0/50` Extreme DR in both waves.

| Suite ID | Robot / Platform | Industry | Sealed OOD (Wilson 95% CI) | Real Physics | ONNX CPU p95 | Cert SHA-256 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `S01_P2B_G1_LOCOMANIP` | Unitree G1 (29-DoF Humanoid Locomanipulation) | Humanoid Robotics & Heavy Logistics | **175/200 (87.5%, 95% CI: 82.2%-91.4%)** | `200/200` | `0.2727 ms` | `edb2fb8a04558f65` |
| `S02_G1_LOCO_APEX` | Unitree G1 (29-DoF Humanoid Locomotion) | Humanoid Robotics | **187/200 (93.5%, 95% CI: 89.2%-96.2%)** | `200/200` | `0.0171 ms` | `f7cdcbccd3d8b78e` |
| `S03_GO2_LOCO_APEX` | Unitree Go2 (12-DoF Quadruped Locomotion) | Industrial Inspection & Quadrupeds | **197/200 (98.5%, 95% CI: 95.7%-99.5%)** | `200/200` | `0.0248 ms` | `9bc193607b36b72f` |
| `S04_P1B_E1E_VLA_ARENA` | ALOHA Bimanual Manipulator (14-DoF VLA Arena) | General-Purpose Bimanual Manipulation | **10/50 (20.0%, 95% CI: 11.2%-33.0%)** | `50/50` | GPU VLA Arena | `f28472b613151240` |
| `S05_FR3_ORCAHAND_INHAND` | Franka FR3 + ORCA Hand v2 (5-Finger Tactile 8x8) | Dexterous Manipulation & Electronics Assembly | **90/100 (90.0%, 95% CI: 82.6%-94.5%)** | `100/100` | `0.0733 ms` | `8594816f6738721a` |
| `S06_LOGISTICS_3AGV` | FR3 + ORCA Hand v2 Multi-Parcel 3-AGV Logistics Cell | Warehouse Logistics & Parcel Automation | **93/100 (93.0%, 95% CI: 86.2%-96.6%)** | `100/100` | `0.1843 ms` | `1a2029d08a8e379f` |
| `S07_SO101_VLA_MULTITASK` | TheRobotStudio SO-101 Bimanual (STS3215 Multi-Task VLA) | Open Hardware Real-Ready Manipulation | **88/100 (88.0%, 95% CI: 80.2%-93.0%)** | `100/100` | `0.1016 ms` | `cb176de3341fe8cc` |
| `S08_M1_DRONE` | M1 6-DOF Quadrotor Drone (Gust-Resilient Inspection) | Aerial Inspection & Delivery | **100/100 (100.0%, 95% CI: 96.3%-100.0%)** | `100/100` | `0.0117 ms` | `78ee854d9b8fb06e` |
| `S09_M2_SURGICAL_DVRK` | M2 dVRK Surgical Manipulator (Sub-mm RCM Precision) | Medical & Surgical Robotics | **100/100 (100.0%, 95% CI: 96.3%-100.0%)** | `100/100` | `0.0094 ms` | `3668b1673438687d` |
| `S10_M3_AUTONOMY` | M3 Autonomous Mobility Vehicle (Dynamic OOD Avoidance) | Autonomous Mobility & Road Vehicles | **100/100 (100.0%, 95% CI: 96.3%-100.0%)** | `100/100` | `0.0082 ms` | `77bcd3bb47fe3891` |
| `S11_M4A_MARINE_ROV` | M4a 6-DOF Underwater ROV (Hydrodynamic Currents) | Marine & Subsea Operations | **95/100 (95.0%, 95% CI: 88.8%-97.8%)** | `100/100` | `0.0305 ms` | `e1a40588d0f0b8e7` |
| `S12_M4B_HOME_LIDAR` | M4b Domestic LiDAR Mobile Robot (Zero-Privilege Indoor) | Domestic & Service Robotics | **95/100 (95.0%, 95% CI: 88.8%-97.8%)** | `100/100` | `0.0524 ms` | `e1a29715405ee3f2` |
| `S13_M5_AGRI_HARVESTER` | M5 Precision Agro Harvester (Delicate Force-Limited Pick) | Precision Agriculture | **94/100 (94.0%, 95% CI: 87.5%-97.2%)** | `100/100` | `0.0148 ms` | `613d57bbc5e3a421` |
| `S14_M6_UR10E_ASSEMBLY` | M6 UR10e Industrial Arm (Force-Compliant Assembly) | Industrial Manufacturing | **90/100 (90.0%, 95% CI: 82.6%-94.5%)** | `100/100` | `0.0123 ms` | `50adf9eb0217089f` |
| `S15_M7_TOWER_CRANE` | M7 Industrial Tower Crane (Anti-Sway Heavy Lift) | Construction & Heavy Machinery | **99/100 (99.0%, 95% CI: 94.5%-99.8%)** | `100/100` | `0.0061 ms` | `f99f5814da7ed579` |
| `S16_M8_EXOSKELETON` | M8 6-DoF Medical Exoskeleton (Wearable Gait Assist) | Healthcare & Wearable Exoskeletons | **200/200 (100.0%, 95% CI: 98.1%-100.0%)** | `200/200` | `0.0192 ms` | `0c2c3fbdf17c11cf` |

---

## 2. Reproducible Cryptographic Verification

```bash
git clone https://github.com/alsi-labs/alsi-gauntlet-public.git
cd alsi-gauntlet-public
bash verify_locks.sh
```

Key master SHA-256 fingerprints:
- `results/fleet_v4/FLEET_V4_LOCK.sha256`: `b33280419f96483f78e62704e099e1f6024bdad623da4da86c4229bde2d8cdbf` (`8/8 PASS`)
- `results/fortress_v45/FORTRESS_V45_LOCK.sha256`: `ab14f8b6027320b7d94371978c1e41b9290ed4df87c193844357145eff41fb58` (`6/6 PASS`, cumulative `60/60`)
- `results/fleet_v4/ALSI_FLEET_V4_CERT_SUMMARY.json` bundle hash: `e3d91d4bbe48b2818ba85758967d9c131117b0eab7d4d9aab4f6863e6dcac437`
- Live browser & serverless verification: [`ALSI Certify Cloud`](https://certify.alsilabs.com) &middot; [`alsilabs.com/investors`](https://alsilabs.com/investors)

---

## 3. Repository Layout

```text
alsi-gauntlet-public/
├── .github/workflows/      # Automated GitHub Actions CI (verify-locks.yml)
├── judge/                  # 8 byte-for-byte SHA-256 sealed Gauntlet v2 judge scripts + GAUNTLET_LOCK.sha256
├── results/
│   ├── cert_*.json         # Legacy Gauntlet v2 certificates & honest failure autopsies
│   ├── vanguard_v3/        # 3/3 Vanguard v3 certificates + VANGUARD_LOCK.sha256
│   ├── multisector/        # 8/8 Multisector Hub certificates + 4 SHA-256 lock manifests + sanitized IP audit
│   ├── fleet_v4/           # 16/16 Fleet Apex v4 certificates + FLEET_V4_LOCK.sha256 + US vs China VLA leaderboard
│   └── fortress_v45/       # APEX v4.5 500-ep Torture Test, Multi-Engine v4.5, VLA Extreme DR & Certify Cloud reports
├── evidence/               # Audited 2x3 visual frame strips (Gauntlet v2, Vanguard v3, Multisector, Fleet v4, v4.5)
├── docs/                   # ALSI_Labs_Technical_Report_v45_2026.pdf
├── tests/                  # Stdlib zero-dependency cryptographic & schema integrity test suite
├── ARCHITECTURE.md         # System architecture, anti-cheat threat model & 4-engine portability contract
├── REPRODUCIBILITY.md      # Step-by-step independent audit & statistical verification guide
├── SECURITY.md             # Vulnerability disclosure, IP governance & zero-secret guarantees
├── CONTRIBUTING.md         # Engineering standards, immutable-lock rules & PR quality gates
├── CITATION.cff            # Official GitHub academic citation metadata
├── Makefile                # Standard engineering entrypoints (make verify, make test, make check)
├── verify_locks.sh         # One-command cryptographic integrity verifier
├── RELEASE_NOTES_v4.5.0.md # Release notes for v4.5.0
└── LICENSE                 # MIT License
```

---

## 4. Radical Honesty & Scope

- **Simulation Ceiling:** All simulation benchmarks remain strictly capped at **TRL 4.0** until validated on physical hardware-in-the-loop (`SO-101` / Unitree hardware in Columbus, Ohio).
- **Data Provenance:** Scripted ALOHA datasets on strictly disjoint training seeds (`[10001..25000]`) and solver contact anomalies (such as Go2's Newton 1.10 MJWarp sphere-foot flip) are disclosed verbatim.
- **`2026-12-31` / `v4.5.0`:** See [ARCHITECTURE.md](ARCHITECTURE.md), [REPRODUCIBILITY.md](REPRODUCIBILITY.md), [SECURITY.md](SECURITY.md), and [CONTRIBUTING.md](CONTRIBUTING.md) for engineering standards, threat model, CI workflow, and reproduction commands (`make check`).
- **Contact:** ALSI Labs LLC &middot; Columbus, Ohio &middot; [https://alsilabs.com](https://alsilabs.com) &middot; `javier@alsilabs.com`
