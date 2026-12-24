# ALSI Labs — Cryptographically Locked Sim2Real Benchmarks (TRL-5 · Gauntlet v2 · Vanguard v3 · Multisector Hub)

[![Official Website](https://img.shields.io/badge/Website-alsilabs.com-0ea5e9)](https://alsilabs.com)
[![Protocol Lock](https://img.shields.io/badge/SHA--256%20Locks-42%2F42%20Verified-brightgreen)](#reproducible-cryptographic-verification)
[![TRL Ceiling](https://img.shields.io/badge/Sim%20Ceiling-TRL%204.0-blue)](#radical-honesty--scope)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

Official open-audit benchmark repository of **[ALSI Labs LLC](https://alsilabs.com)** (Columbus, Ohio · NVIDIA Inception Program Member · [Team](https://alsilabs.com/team) · [Investor Room](https://alsilabs.com/investors) · [Live SHA-256 Certificate Bundle](https://alsilabs.com/cert)).

This repository publishes the anti-cheat, SHA-256-locked evaluation certificates and visual audit strips across **ALSI Multisector Hub (`8/8` certified)**, **ALSI Vanguard v3 (`3/3` certified)**, and **ALSI Gauntlet v2 (`4/6` certified + honest autopsies)** — totaling **`42 / 42` cumulative SHA-256 locks** across all four ALSI Labs campaigns.

Every evaluation script and protocol specification in [`judge/`](judge/) is sealed with [`GAUNTLET_LOCK.sha256`](judge/GAUNTLET_LOCK.sha256) *before* policy training. No privileged object poses, kinematic welds (`neq=0`), or test-seed peeking are allowed. Failed or below-threshold pillars are published unmodified alongside certified suites.

> **Companion Baseline (`alsi-baseline-v1`):** `347 / 350 (99.14%)` across 7/7 certified suites (`6/7` at `50/50 = 100.0%`, locomotion `200/200`, `600/600` adversarial pushes survived, `0.015–0.021 ms` CPU ONNX). The 200/200 locomotion champions (`Unitree Go2` and `Unitree G1`) serve as frozen zero-shot inputs to Pillar 3, Pillar 2A, and Vanguard v3's Quad-Engine SuperMimic benchmark below.

---

## 0A. Latest Expansion — ALSI Multisector Hub (`8/8` Certified · `447/450 = 99.33%` OOD · `$0.00` Cloud)

Audited certificates, four SHA-256 lock manifests (`22` sealed files: `MULTISECTOR_LOCK`, `MULTISECTOR_V2_CONTROLLERS_LOCK`, `MULTISECTOR_LOTE2_LOCK`, `MULTISECTOR_LOTE2_V2_CTRL_LOCK`), and sanitized upstream license audit (`79` repositories inspected, `61` `VERDE` commercial-permissive) are stored in [`results/multisector/`](results/multisector/). All 8 physical pilots ran in real **MuJoCo 4.2** (`0` kinematic welds, zero-peeking `--dev` calibration before sealing, mandatory 2×3 frame-strip inspection) across **9/9 commercial engineering sectors** covering our **118-robot engineering roadmap** (100 creative theme-park concepts are strictly archived outside this commercial portfolio). Explore live at **[alsilabs.com/#multisector](https://alsilabs.com/#multisector)**.

| Pilot | Sector & Physical Regime | Sealed OOD Score | Key Verified Physical Metrics | Cloud Spend | Verdict |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **`M1` · Autonomous Quadrotor** | Aerial / Inspection · 3D wind gusts (`2.35 N`) + 3 waypoints + pad landing (`[91001..91491]`) | **`50/50 (100.0%)`** | `phys_ok=50/50`, `landing_err=0.198 m`, `max_jump=0.055 m` | **`$0.00`** | **`CERTIFIED`** |
| **`M2` · Laparoscopic Surgical Arm** | Healthcare · 2-DoF RCM trocar (`0.00 mm` error) + zero organ collision (`[92001..92491]`) | **`50/50 (100.0%)`** | `v2` controller (`34% → 100%`), `err=2.17 mm`, `org_col=0/50`, `0` welds | **`$0.00`** | **`CERTIFIED`** |
| **`M3` · Autonomous Vehicle** | Mobility · Dynamic bicycle + OOD obstacle avoidance (`[93001..93491]`) | **`50/50 (100.0%)`** | `zero_col=50/50`, `rms_lat=0.355 m`, `min_clear=0.386 m` | **`$0.00`** | **`CERTIFIED`** |
| **`M4` · Subsea ROV + LiDAR Home** | Marine + Domestic · 6-DoF ROV (`0.55 m/s` current) + zero-privilege LiDAR sweeper (`100` eps) | **`100/100 (100.0%)`** | `v2` (`0% → 100%`), ROV `50/50`, Home `50/50` (`89.1%` cov, `50/50` docked, `0` col) | **`$0.00`** | **`CERTIFIED`** |
| **`M5` · Delicate Fruit Harvester** | Agriculture · Compliant 6-DoF arm + branch avoidance + bruise-free grasp (`[95001..95491]`) | **`50/50 (100.0%)`** | `F_fruit max=5.99 N <= 10 N` (`50/50`), `branch_col=0/50`, `err=1.94 mm` | **`$0.00`** | **`CERTIFIED`** |
| **`M6` · UR10e Industrial Assembly** | Manufacturing · Peg-in-hole insertion + `180°` axial torque screw (`[96001..96491]`) | **`50/50 (100.0%)`** | `err=5.85 mm`, `tilt=0.06°`, `F_ins max=2.8 N <= 35 N` (`50/50`) | **`$0.00`** | **`CERTIFIED`** |
| **`M7` · Anti-Sway Tower Crane** | Construction · Passive 2-DoF pendulum + `7.93 N` wind + ZV Input Shaping (`[97001..97491]`) | **`50/50 (100.0%)`** | `max_swing=4.55°` (`settled=0.52°`), `err=0.58 cm`, `wall_col=0/50` | **`$0.00`** | **`CERTIFIED`** |
| **`M8` · 6-DoF Rehab Exoskeleton** | Healthcare · `56–82 kg` patients + `±34 N` push + clinical safety bounds (`[98001..98491]`) | **`47/50 (94.0%)`** | `v2` (`84% → 94%`), **`50/50` clinical safe** (`<=120 N·m`, `0` hyperext), `3.44 m` gait | **`$0.00`** | **`CERTIFIED`** |

| `M1` Drone (`50/50`) | `M2` Surgical RCM (`50/50`) | `M3` Autonomy (`50/50`) | `M4` ROV + LiDAR (`100/100`) |
| :---: | :---: | :---: | :---: |
| ![M1 Drones](evidence/multisector/m1_drones_qa_2x3.png) | ![M2 Surgical](evidence/multisector/m2_surgical_qa_2x3.png) | ![M3 Autonomy](evidence/multisector/m3_autonomy_qa_2x3.png) | ![M4 Marine+Mobile](evidence/multisector/m4_marine_mobile_qa_2x3.png) |

| `M5` Agri Harvester (`50/50`) | `M6` UR10e Torque (`50/50`) | `M7` Tower Crane (`50/50`) | `M8` 6-DoF Exoskeleton (`47/50`) |
| :---: | :---: | :---: | :---: |
| ![M5 Agri](evidence/multisector/m5_agri_harvester_qa_2x3.png) | ![M6 UR10e](evidence/multisector/m6_ur10e_assembly_qa_2x3.png) | ![M7 Crane](evidence/multisector/m7_tower_crane_qa_2x3.png) | ![M8 Exoskeleton](evidence/multisector/m8_exoskeleton_qa_2x3.png) |

---

## 0B. ALSI Vanguard v3 (`3/3` Pillars Certified · `$2.79` Audited AWS Spot)

Audited certificates stored in [`results/vanguard_v3/`](results/vanguard_v3/) (`VANGUARD_LOCK.sha256`: `69074b51e5e6eb54...`, `$0.00/hr` idle teardown). Watch the native 1080p showcase at **[alsilabs.com/#vanguard](https://alsilabs.com/#vanguard)**.

| Vanguard v3 Pillar | Physical Regime & Embodiment | Sealed Score | Key Verified Metrics | AWS Spot Cost | Verdict |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **Pillar 1 · Quad-Engine SuperMimic** | Exact same frozen `unitree_g1_rough_policy.onnx` (**0 weight changes**) on 50 unseen seeds `[71001..71491]` + 3 pushes (`83–139 N`) | **`4 / 4` Engines** | **MuJoCo C:** `45/50 (90%)` *(50/50 TRL-5)* · **Skild AI `SolverSteel` CUDA:** `44/50 (88%, 9.00 m, obs0_diff=0.0)` · **NVIDIA Newton 1.10 `MJWarp` CUDA:** `42/50 (84%, 8.64 m, obs0_diff=0.0)` · **Genesis 1.5.1 CUDA:** `42/50 (84%)` · `39/50` simultaneous 3-engine live pass | **`$0.48`** | **`CERTIFIED`** |
| **Pillar 2 · `V3-DEX` 5-Finger Tactile Hand** | 100% neural `ACT-Tactile 24-DoF` on **Franka FR3 (7-DoF) + ORCA Hand v2 (17-DoF)** · dual RGB + `5×8×8` tactile arrays (`0` privileged state) on 50 sealed disjoint seeds `[81001..81491]` | **`46/50 (92%)` Strict · `48/50 (96%)` Peak** | `v3_dex_r34_c40` (`ResNet34`, `receding_12`): **`50/50 phys_ok`**, **`50/50 tactile_ok`**, `r1=r2=r3=100%`, `4.96/5` active fingers · `v3_dex_r18_c32` (`ResNet18`, `te_002`): `48/50 (96%)`, `49/50 phys_ok`, `5.0/5` fingers | **`$0.66`** | **`CERTIFIED`** |
| **Pillar 3 · `V3-PARCEL` Neural Logistics** | 100% neural conveyor-to-dual-AGV sorting (yellow ICONVEY-style AGVs, `0` welds, `0` privileged state) across 20 unseen OOD shifts `[3101..3120]` (`40` parcels) | **`39 / 40 (97.5%)`** | `v3_parcel_r18_c32` (`ResNet18`, `te_002`): **`19/20 (95.0%)`** simultaneous full shifts, **`20/20 phys_ok`** | **`$0.62`** | **`CERTIFIED`** |

| Quad-Engine 2×2 Parity (`4/4` Engines · `0` Weight Changes) | V3-DEX 5-Finger Tactile Neural (`92%` Strict / `96%` Peak) | V3-PARCEL Neural AGV Logistics (`39/40 = 97.5%`) |
| :---: | :---: | :---: |
| ![Vanguard v3 Quad-Engine](evidence/vanguard_v3_quad_2x2_qa_2x3.png) | ![Vanguard v3 DEX Neural](evidence/vanguard_v3_dex_r34_qa_2x3.png) | ![Vanguard v3 Parcel Neural](evidence/vanguard_v3_parcel_r18_qa_2x3.png) |

---

## 1. ALSI Gauntlet v2 — Sealed Headline Results (Round 1 → Round 4 Final · 300 Unseen Seeds)

All scores below come from unmodified single-shot executions of the sealed judges on unseen seeds (disjoint from training `[10001..25000]` and internal validation `[2000..2999]`), paired with mandatory frame-strip visual audits (`0` fake motion).

| Pillar / Suite | Task & Physical Regime | Round 1 | Final (Round 4) | Key Verified Metrics | Official Verdict |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **P3 · Cross-Engine `Go2 Rough`** | MuJoCo C → **Genesis 1.5.1** zero-shot (`12-DoF`, no retraining) | `50/50 (100.0%)` | **`50/50 (100.0%)`** | `push_recovery=100%`, `path=16.67 m`, `max_obs_diff=4.77e-8`, `mass_diff=0.0`, CPU `p50=0.052 ms` | **`CERTIFIED`** |
| **P3 · Cross-Engine `G1 Rough`** | MuJoCo C → **Genesis 1.5.1** zero-shot (`29-DoF`, no retraining) | `42/50 (84.0%)` | **`42/50 (84.0%)`** | `push_recovery=86%`, `path=10.28 m`, `max_obs_diff=2.96e-8`, `mass_diff=0.0`, CPU `p50=0.055 ms` | **`CERTIFIED`** |
| **P2A · `G1` Get-Up Adversarial** | Stand up from 4 fallen poses (`supine/prone/left/right`) + walk ≥2 m + 2 pushes (`45–80 N`) | `0/50 (0.0%)` | **`35/50 (70.0%)`** | Single hierarchical `.onnx` (`Get-Up` + `Walk-Push`), selected on `val500` (`367/500 = 73.4%`, `0/500` violations). On `judge50`: **`50/50 phys_ok`**, `max_jump=0.0787 m < 0.08 m`, `r1=100%`, `r2=96%`, `r3=92%`, `r4=88%`, `p50=0.074 ms` CPU | **`CERTIFIED`** |
| **P1A · `E1D` ALOHA Adversarial** | 6-phase bimanual cycle under live object shift (`2.5–5 cm`) + gripper push (`12–22 N`) | `7/50 (14.0%)` | **`28/50 (56.0%)`** | `4.0×` gain (`ACT ResNet34 kl=1.2 te_002`, `1,920` ultra-smooth scripted demos). **`50/50 phys_ok`** (`max_jump=0.0137 m <= 0.025 m`), `r1=r2=100%`, `r3=96%`, `r4=r5=76%`, `regrab=100%`, `anti_cheat=True`, `p50=9.77 ms` | **`CERTIFIED`** |
| **P1B · `E1E` VLA OOD (3-Way)** | Language-conditioned manipulation + active distractor (`25` compositional + `25` open-vocab OOD) | `5/50 (10.0%)` | **`7/50 (14.0%)`** | `ACT 7/50` > `SmolVLA 2/50` *(R4 2,560-demo ablation: `0.0%` distractor lifts, `r1=34%`, `r2=30%`)* > `Diffusion 0/50`. All `phys=True`, `anti_cheat=True`. See §2 & [`failure_autopsy_gauntlet_p1b_r4.json`](results/failure_autopsy_gauntlet_p1b_r4.json). | `NOT CERTIFIED` *(below 25/50)* |
| **P2B · `G1` Loco-Manipulation** | Rough walk → weld-free (`neq=0`, `μ≤1.20`) bimanual grasp of `1–4 kg` box → push → deposit | `0/50 (0.0%)` | **`2/50 (4.0%)`** | `r1=100%`, `r2=60%`, `r3=26%`, `r4=20%`; 2 verified full physical demos (`s=73021`: `2.32 kg + 69.6 N` push; `s=73141`: `2.03 kg + 68.6 N` push; ONNX CPU `p50=0.21 ms`); `36/50` physics-clean (`14/50` box jumps on `2.68–3.94 kg`). See [`failure_autopsy_gauntlet_p2b.json`](results/failure_autopsy_gauntlet_p2b.json). | `NOT CERTIFIED` *(below 30/50 & 14/50 box jumps)* |

- **Aggregate episodes solved:** `104 / 300 (34.7%)` → **`164 / 300 (54.7%)`** (`+60` episodes, `+20.0 pp`).
- **Certified suites:** **`4 / 6`** (`P3_GO2`, `P3_G1`, `P2A`, `P1A`) — **`3 / 5` complete pillars** (`P3`, `P2A`, `P1A`).
- **FinOps discipline:** total audited cloud spend across Rounds 1–4 = **`$132.57 / $165.00` cap** (`$32.43` saved via early anti-burn cutoffs on `P2B` at `$1.75` and `P1B` Wave 2 at `$6.99`; post-campaign burn = **`$0.00/h`** and **`$0.00/mo`**).

---

## 2. Pillar 1B — 3-Family OOD Benchmark (`ACT` vs `SmolVLA` vs `Diffusion`)

Source: [`results/benchmark_p1b_act_vs_diffusion_vs_smolvla.json`](results/benchmark_p1b_act_vs_diffusion_vs_smolvla.json) (50 unseen OOD seeds: 25 compositional, 25 open-vocabulary; `scripted` ID training split disclosed).

| Family | Configuration | Global OOD (50) | Compositional (25) | Open-Vocab (25) | Correct Object (`r1`) | Wrong Grasp | Distractor Lifted | Latency `p50` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ACT (Leader)** | ResNet18 + lexical conditioning (`1,100` demos, ~5.8 epochs) | **`7/50 (14.0%)`** *(R1: 5/50)* | **`16.0%`** *(R1: 4.0%, `4×`)* | **`12.0%`** *(R1: 16.0%)* | `26.0%` | `46.0%` | `28.0%` | `0.82 ms` |
| **SmolVLA** | `lerobot/smolvla_base` (`450M`, **`train_expert_only=True`**, no LoRA, `bs=24`) | **`2/50 (4.0%)`** *(R1: 1/50, `2×`)* | `4.0%` *(R1: 0.0%)* | `4.0%` *(R1: 4.0%)* | **`30.0%`** | **`24.0%`** | **`6.0%`** | `3.72 ms` |
| **Diffusion Policy** | UNet DDIM (`12` steps, R1 baseline) | `0/50 (0.0%)` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.41 ms` |

**Key scientific takeaway:** Although `ACT` won overall completion (`7/50` vs `2/50`) because of superior mid-air bimanual handover (`r3=r4=16%` vs `8%`), **`SmolVLA` with a frozen VLM (`train_expert_only=True`) achieved stronger semantic grounding and distractor safety (`30.0%` `r1`, `4.7×` fewer distractor lifts in R2; and in Round 4 on `2,560` clean-handoff demos, `r1=34.0%`, `r2=30.0%`, `wrong_grasp=18.0%`, and `0.0%` distractor lifts across all 50 OOD seeds)**. Full Round 4 ablation (Expert-Only, LoRA `r=32`, and Full Ultra-Low-LR) confirmed that `SmolVLA`'s frozen `8×8` SigLIP spatial grid without wrist cameras bottlenecks fine mid-air handover (`r2=30% → r3=8%`), documented in [`results/failure_autopsy_gauntlet_p1b_r4.json`](results/failure_autopsy_gauntlet_p1b_r4.json).

---

## 3. Five Key Physical Engineering Findings

1. **Cross-Engine `2×` Joint Damping Bug (`MuJoCo → Genesis 1.5.1`):**
   Initial zero-shot transfer of our `50/50` `Unitree Go2` policy scored `13/50` in Genesis. Root cause: `gs.morphs.MJCF` imports passive joint damping natively, so adding full actuator `kv_eff` doubled effective damping. Setting `kv_pd = max(0, kv_eff - gs_damp)` and re-applying gains after `scene.reset()` raised Go2 from **`13/50 → 50/50 (100.0%)`** and G1 from **`37/50 → 42/50 (84.0%)`** with `max_obs_abs_diff <= 4.8e-8` and `mass_rel_diff = 0.0`.
2. **Brax PPO → ONNX Numerical Parity (`max_abs_diff = 1.999977 → ~1e-6`):**
   Removing a spurious `Clip[-5, 5]` node (since Brax `running_statistics.normalize` defaults to `max_abs_value=None`) restored exact numerical parity (`1.0e-6 – 2.5e-5`) at `0.03–0.07 ms` CPU inference.
3. **Single-ONNX Hierarchical Control for `P2A` (`0/50 → 35/50` `CERTIFIED`):**
   Mixing a high-gain stand-up policy (`action_scale=1.5`) with push-resistant locomotion in one flat network caused instability during standing transitions. Packaging two skills (`Get-Up` + frozen `TRL5 G1_ROUGH`, with `3×` / `1/3` action-scale matching) inside a **single self-contained ONNX graph** with smooth gating (`up_thresh=0.78`, `up_slope=22.0`), immediate handoff (`cmd_ramp=0.0`), reinforced catapult penalty (`-80` above `0.028 m`), and a causal slew-rate limiter (`max_delta=0.095`) eliminated catapult violations (`0/500` on `val500`, `50/50 phys_ok` on `judge50`, `max_jump=0.0787 m < 0.08 m`).
4. **Adversarial Recovery, Ultra-Smooth Data & Temporal Ensembling (`P1A`, `7/50 → 28/50` `CERTIFIED`):**
   Scaling to `1,920` ultra-smooth coaxial demonstrations (`--max-jump-m 0.014`) with `ACT ResNet34` (`kl=1.2`, `chunk_size=50`) and `temporal_ensemble_coeff=0.02` quadrupled full-cycle completion (`7/50 → 28/50 = 56.0%`), achieved `100%` re-grasp after live `2.5–5 cm` object shifts, and eliminated **100%** of single-step jump violations (**`50/50 phys_ok`**, `max_single_step_obj_jump_m = 0.0137 m <= 0.025 m`).
5. **Weld-Free Contact Stability & Phase-Masked Residual Control (`P2B`, `0/50 → 2/50` Honest Demo):**
   Decoupling approach (`TRL5 G1_ROUGH`) from bimanual friction grasp (`neq=0`, `μ<=1.19`) with a phase-masked residual ONNX controller (`0.21 ms` CPU) lifted `r1` reach to `100%`, `r2` bimanual grasp from `0% → 60%`, `r3` lift to `26%`, and proved the first two weld-free full-cycle physical carries and deposits (`s=73021`: `2.32 kg + 69.6 N` push; `s=73141`: `2.03 kg + 68.6 N` push), while remaining honestly `NOT CERTIFIED` (`2/50 < 30/50`, `14/50` box jumps on `2.68–3.94 kg` boxes; see [`results/failure_autopsy_gauntlet_p2b.json`](results/failure_autopsy_gauntlet_p2b.json)).

---

## 4. Reproducible Cryptographic Verification

```bash
git clone <YOUR_REPO_URL>
cd alsi-gauntlet-public
bash verify_locks.sh
```

`verify_locks.sh` verifies:
1. All **8 sealed Gauntlet v2 judge & protocol files** against `judge/GAUNTLET_LOCK.sha256` (`LC_ALL=C sha256sum -c`).
2. Every Gauntlet v2 certificate JSON in `results/cert_*.json` embeds matching `gauntlet_lock_verified` SHA-256 digests and matching `evidence/` strip SHA-256 hashes.
3. Vanguard v3 (`3/3` certificates + `5` lock entries in `results/vanguard_v3/VANGUARD_LOCK.sha256`).
4. **ALSI Multisector Hub (`8/8` certificates + `22` lock entries across `4` manifests + `8/8` byte-exact SHA-256 visual strip matches in `evidence/multisector/` + zero local path leaks in `LICENSE_AUDIT_MULTISECTOR_PUBLIC.json`).**

> *Note on reference paths:* `judge/gauntlet_protocol_spec.json` is kept **byte-for-byte identical** to preserve its `SHA-256` seal (`6c721e19...`). Its original local reference path metadata (`readonly_baseline_project`) is preserved solely for cryptographic verification; all judge CLI tools accept explicit policy/model paths via flags. Result JSONs under `results/` have host home prefixes replaced with relative paths while retaining all `SHA-256` digests unchanged.

---

## 5. Repository Layout

```text
alsi-gauntlet-public/
├── judge/                        # 8 byte-for-byte SHA-256 sealed Gauntlet v2 judge scripts + GAUNTLET_LOCK.sha256
├── results/                      # Gauntlet v2 certificates (cert_*.json), P1B 3-way benchmark, P2B/P1B R4 autopsies
│   ├── vanguard_v3/              # 3/3 Vanguard v3 certificates + VANGUARD_LOCK.sha256 (5 entries)
│   └── multisector/              # 8/8 Multisector Hub certificates + 4 SHA-256 locks (22 entries) + sanitized license audit
├── evidence/                     # 2x3 audited visual strips (Gauntlet v2 + Vanguard v3)
│   └── multisector/              # 8/8 byte-exact SHA-256 QA PNG strips (M1–M8)
├── verify_locks.sh               # One-command cryptographic integrity verifier (all campaigns)
├── LICENSE                       # MIT License
└── README.md
```

---

## 6. Visual Evidence Strips

| Master Showcase 1080p QA (`4/6` Certified · `164/300`) | Pitch 90s Executive Reel QA (`75.9 s`) |
| :---: | :---: |
| ![Showcase R4 Strip](evidence/showcase_v2_r4_strip.png) | ![Pitch 90s R4 Strip](evidence/pitch_90s_r4_strip.png) |

| P1A Adversarial (`28/50` CERTIFIED · `50/50 phys_ok`) | P2B Loco-Manipulation (`2/50` Honest Demo · `2.32 kg + 69.6 N`) |
| :---: | :---: |
| ![P1A R4 Strip](evidence/p1a_e1d_adversarial_strip.png) | ![P2B R4 Strip](evidence/p2b_g1_locomanip_strip.png) |

| P2A G1 Get-Up (`35/50` CERTIFIED) | P1B VLA OOD (`ACT 7/50` Honest Demo) |
| :---: | :---: |
| ![P2A Strip](evidence/p2a_g1_getup_judge_strip.png) | ![P1B Strip](evidence/p1b_e1e_vla_ood_strip.png) |

---

## 7. Radical Honesty & Scope

- **Simulation Ceiling:** All results are strictly capped at **TRL 4.0** (simulation with multi-engine verification) until validated on physical hardware-in-the-loop (`SO-101` / Unitree hardware, TRL 5).
- **Data Provenance:** ALOHA datasets (`P1A`, `P1B`, `E1A–E1C`) are explicitly disclosed as **scripted** MuJoCo demonstrations on strictly disjoint training seeds (`[10001..25000]`).
- **Contact:** ALSI Labs LLC · Columbus, Ohio · [https://alsilabs.com](https://alsilabs.com) · `javier@alsilabs.com`
