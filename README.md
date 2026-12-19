# ALSI Gauntlet v2 — Cryptographically Locked Sim2Real & Physical AI Benchmark

[![Protocol Lock](https://img.shields.io/badge/SHA--256%20Lock-8%2F8%20Verified-brightgreen)](#reproducible-cryptographic-verification)
[![TRL Ceiling](https://img.shields.io/badge/Sim%20Ceiling-TRL%204.0-blue)](#radical-honesty--scope)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

**ALSI Gauntlet v2** is an anti-cheat, SHA-256-locked multi-engine evaluation suite for real-physics robotics policies across **5 pillars** (300 unseen, mathematically disjoint evaluation seeds) developed by **ALSI Labs LLC** (Columbus, Ohio).

Every evaluation script and protocol specification in [`judge/`](judge/) is sealed with [`GAUNTLET_LOCK.sha256`](judge/GAUNTLET_LOCK.sha256) *before* policy training. No privileged object poses, kinematic welds (`neq=0`), or test-seed peeking are allowed. Failed or below-threshold pillars are published unmodified alongside certified suites.

> **Companion Baseline (`alsi-baseline-v1`):** `347 / 350 (99.14%)` across 7/7 certified suites (`6/7` at `50/50 = 100.0%`, locomotion `200/200`, `600/600` adversarial pushes survived, `0.015–0.021 ms` CPU ONNX). The 200/200 locomotion champions (`Unitree Go2` and `Unitree G1`) serve as frozen zero-shot inputs to Pillar 3 and the walking skill of Pillar 2A below.

---

## 1. Sealed Headline Results (Round 1 → Round 2 · 300 Unseen Seeds)

All scores below come from unmodified single-shot executions of the sealed judges on unseen seeds (disjoint from training `[10001..25000]` and internal validation `[2000..2999]`), paired with mandatory frame-strip visual audits (`0` fake motion).

| Pillar / Suite | Task & Physical Regime | Round 1 | Round 2 (Final) | Key Verified Metrics | Official Verdict |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **P3 · Cross-Engine `Go2 Rough`** | MuJoCo C → **Genesis 1.5.1** zero-shot (`12-DoF`, no retraining) | `50/50 (100.0%)` | **`50/50 (100.0%)`** | `push_recovery=100%`, `path=16.67 m`, `max_obs_diff=4.77e-8`, `mass_diff=0.0`, CPU `p50=0.052 ms` | **`CERTIFIED`** |
| **P3 · Cross-Engine `G1 Rough`** | MuJoCo C → **Genesis 1.5.1** zero-shot (`29-DoF`, no retraining) | `42/50 (84.0%)` | **`42/50 (84.0%)`** | `push_recovery=86%`, `path=10.28 m`, `max_obs_diff=2.96e-8`, `mass_diff=0.0`, CPU `p50=0.055 ms` | **`CERTIFIED`** |
| **P2A · `G1` Get-Up Adversarial** | Stand up from 4 fallen poses (`supine/prone/left/right`) + walk ≥2 m + 2 pushes (`45–80 N`) | `0/50 (0.0%)` | **`35/50 (70.0%)`** | Single hierarchical `.onnx` (`Get-Up` + `Walk-Push`), selected on `val500` (`367/500 = 73.4%`, `0/500` violations). On `judge50`: **`50/50 phys_ok`**, `max_jump=0.0787 m < 0.08 m`, `r1=100%`, `r2=96%`, `r3=92%`, `r4=88%`, `p50=0.074 ms` CPU | **`CERTIFIED`** |
| **P1A · `E1D` ALOHA Adversarial** | 6-phase bimanual cycle under live object shift (`2.5–5 cm`) + gripper push (`12–22 N`) | `7/50 (14.0%)` | **`23/50 (46.0%)`** *(R3; R2: 21/50)* | `3.3×` gain (`ACT ResNet34 c50 kl=1.2 te_002`, 1,330 scripted demos incl. 450 hard-coaxial). `48/50 phys_ok`, `r1=r2=100%`, `r3=94%`, `r4=r5=48%`, `regrab=100%`, `max_jump=0.0318 m` (`val20: 12/20, 20/20 phys`). | `REJECTED` *(below 28/50 & 2/50 jumps > 25 mm)* |
| **P1B · `E1E` VLA OOD (3-Way)** | Language-conditioned manipulation + active distractor (`25` compositional + `25` open-vocab OOD) | `5/50 (10.0%)` | **`7/50 (14.0%)`** | `ACT 7/50` > `SmolVLA 2/50` (`2×`) > `Diffusion 0/50` (1,100 scripted ID demos). All `phys=True`, `anti_cheat=True`. See §2. | `REJECTED` *(below 25/50)* |
| **P2B · `G1` Loco-Manipulation** | Rough walk → weld-free (`neq=0`, `μ≤1.20`) bimanual grasp of `1–4 kg` box → push → deposit | `0/50 (0.0%)` | **`0/50 (0.0%)`** | `r1` reach improved `74% → 100% (50/50)`; `max_box_single_step_jump_m` reduced **`19,248×`** (`265,422 m → 13.79 m`) | `REJECTED` *(0/50 full cycle)* |

- **Aggregate episodes solved:** `104 / 300 (34.7%)` → **`157 / 300 (52.3%)`** (`+53` episodes, `+17.6 pp`).
- **Certified suites:** `3 / 6` (`P3_GO2`, `P3_G1`, `P2A`) — `2 / 5` complete pillars (`P3` and `P2A`).
- *(Note: Round 3 completed on `P1A` (1,330 demos incl. 450 hard-coaxial): `ResNet34 c50 kl=1.2` `23/50` (`48/50 phys_ok`), `ResNet18 c50 kl=0.5` `23/50` (`47/50 phys_ok`), `ResNet18 c50 kl=1.2` `22/50` (`48/50 phys_ok`).)*

---

## 2. Pillar 1B — 3-Family OOD Benchmark (`ACT` vs `SmolVLA` vs `Diffusion`)

Source: [`results/benchmark_p1b_act_vs_diffusion_vs_smolvla.json`](results/benchmark_p1b_act_vs_diffusion_vs_smolvla.json) (50 unseen OOD seeds: 25 compositional, 25 open-vocabulary; `scripted` ID training split disclosed).

| Family | Configuration | Global OOD (50) | Compositional (25) | Open-Vocab (25) | Correct Object (`r1`) | Wrong Grasp | Distractor Lifted | Latency `p50` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ACT (Leader)** | ResNet18 + lexical conditioning (`1,100` demos, ~5.8 epochs) | **`7/50 (14.0%)`** *(R1: 5/50)* | **`16.0%`** *(R1: 4.0%, `4×`)* | **`12.0%`** *(R1: 16.0%)* | `26.0%` | `46.0%` | `28.0%` | `0.82 ms` |
| **SmolVLA** | `lerobot/smolvla_base` (`450M`, **`train_expert_only=True`**, no LoRA, `bs=24`) | **`2/50 (4.0%)`** *(R1: 1/50, `2×`)* | `4.0%` *(R1: 0.0%)* | `4.0%` *(R1: 4.0%)* | **`30.0%`** | **`24.0%`** | **`6.0%`** | `3.72 ms` |
| **Diffusion Policy** | UNet DDIM (`12` steps, R1 baseline) | `0/50 (0.0%)` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.41 ms` |

**Key scientific takeaway:** Although `ACT` won overall completion (`7/50` vs `2/50`) because of superior mid-air bimanual handover (`r3=r4=16%` vs `8%`), **`SmolVLA` with a frozen VLM (`train_expert_only=True`) achieved the highest correct-object grasp rate (`30.0%` vs `26.0%`) and lifted `4.7×` fewer distractors (`6.0%` vs `28.0%`)**. Unfreezing `SmolVLM2` at `lr=1e-4` (`train_expert_only=False`) caused catastrophic forgetting of OOD language grounding (`r1` dropped from `28% → 10%`, `0/50`).

---

## 3. Five Key Physical Engineering Findings

1. **Cross-Engine `2×` Joint Damping Bug (`MuJoCo → Genesis 1.5.1`):**
   Initial zero-shot transfer of our `50/50` `Unitree Go2` policy scored `13/50` in Genesis. Root cause: `gs.morphs.MJCF` imports passive joint damping natively, so adding full actuator `kv_eff` doubled effective damping. Setting `kv_pd = max(0, kv_eff - gs_damp)` and re-applying gains after `scene.reset()` raised Go2 from **`13/50 → 50/50 (100.0%)`** and G1 from **`37/50 → 42/50 (84.0%)`** with `max_obs_abs_diff <= 4.8e-8` and `mass_rel_diff = 0.0`.
2. **Brax PPO → ONNX Numerical Parity (`max_abs_diff = 1.999977 → ~1e-6`):**
   Removing a spurious `Clip[-5, 5]` node (since Brax `running_statistics.normalize` defaults to `max_abs_value=None`) restored exact numerical parity (`1.0e-6 – 2.5e-5`) at `0.03–0.07 ms` CPU inference.
3. **Single-ONNX Hierarchical Control for `P2A` (`0/50 → 35/50` `CERTIFIED`):**
   Mixing a high-gain stand-up policy (`action_scale=1.5`) with push-resistant locomotion in one flat network caused instability during standing transitions. Packaging two skills (`Get-Up` + frozen `TRL5 G1_ROUGH`, with `3×` / `1/3` action-scale matching) inside a **single self-contained ONNX graph** with smooth gating (`up_thresh=0.78`, `up_slope=22.0`), immediate handoff (`cmd_ramp=0.0`), reinforced catapult penalty (`-80` above `0.028 m`), and a causal slew-rate limiter (`max_delta=0.095`) eliminated catapult violations (`0/500` on `val500`, `50/50 phys_ok` on `judge50`, `max_jump=0.0787 m < 0.08 m`).
4. **Adversarial Recovery & Temporal Ensembling (`P1A`, `7/50 → 21/50`):**
   Scaling clean demonstrations to `860` episodes, using `chunk_size=50` (outperforming `75`), and switching from open-loop / `receding_25` to `temporal_ensemble_coeff=0.01` (`n_action_steps=1`) tripled full-cycle completion (`7/50 → 21/50`), achieved `100%` `r4→r6` conversion (`21/21`), and cut single-step object-jump violations (`> 25 mm`) from `14/50` (R1) to `2/50` (`48/50 phys_ok`).
5. **Weld-Free Contact Stability (`P2B`):**
   Softening box-contact `solref` to `0.016 1.2` (`neq=0`, `μ=1.15`) and decoupling approach (`TRL5 G1_ROUGH`) from bimanual grasp raised `r1` reach from `74% → 100% (50/50)` and lowered peak single-step box jump by **`19,248×`** (`265,422 m → 13.79 m`), while full-cycle lift-carry-deposit remains an open research problem (`0/50`).

---

## 4. Reproducible Cryptographic Verification

```bash
git clone <YOUR_REPO_URL>
cd alsi-gauntlet-public
bash verify_locks.sh
```

`verify_locks.sh` verifies:
1. All **8 sealed judge & protocol files** against `judge/GAUNTLET_LOCK.sha256` (`LC_ALL=C sha256sum -c`).
2. Every certificate JSON in `results/cert_*.json` embeds matching `gauntlet_lock_verified` SHA-256 digests.
3. Every visual audit strip present in `evidence/` matches the `strip_sha256` recorded in its corresponding certificate.

> *Note on reference paths:* `judge/gauntlet_protocol_spec.json` is kept **byte-for-byte identical** to preserve its `SHA-256` seal (`6c721e19...`). Its original local reference path metadata (`readonly_baseline_project`) is preserved solely for cryptographic verification; all judge CLI tools accept explicit policy/model paths via flags. Result JSONs under `results/` have host home prefixes replaced with relative paths while retaining all `SHA-256` digests unchanged.

---

## 5. Repository Layout

```text
alsi-gauntlet-public/
├── judge/                  # 8 byte-for-byte SHA-256 sealed judge scripts + GAUNTLET_LOCK.sha256
├── results/                # Sealed certificates (cert_*.json), P1B 3-way benchmark, P2B R2 summary
├── evidence/               # 2x3 audited visual strips (matching strip_sha256 where applicable)
├── verify_locks.sh         # One-command cryptographic integrity verifier
├── LICENSE                 # MIT License
└── README.md
```

---

## 6. Visual Evidence Strips

| P3 Cross-Engine (Go2 50/50 · G1 42/50) | P2A G1 Get-Up (35/50 CERTIFIED) |
| :---: | :---: |
| ![Showcase R2 Strip](evidence/showcase_v2_r3_strip.png) | ![P2A Strip](evidence/p2a_g1_getup_judge_strip.png) |

| P1A Adversarial (23/50, 0-slip) | P1B VLA OOD (ACT 7/50) |
| :---: | :---: |
| ![P1A Strip](evidence/p1a_e1d_adversarial_strip.png) | ![P1B Strip](evidence/p1b_e1e_vla_ood_strip.png) |

---

## 7. Radical Honesty & Scope

- **Simulation Ceiling:** All results are strictly capped at **TRL 4.0** (simulation with multi-engine verification) until validated on physical hardware-in-the-loop (`SO-101` / Unitree hardware, TRL 5).
- **Data Provenance:** ALOHA datasets (`P1A`, `P1B`, `E1A–E1C`) are explicitly disclosed as **scripted** MuJoCo demonstrations on strictly disjoint training seeds (`[10001..25000]`).
- **Contact:** ALSI Labs LLC · Columbus, Ohio · [https://alsilabs.com](https://alsilabs.com) · `javier@alsilabs.com`
