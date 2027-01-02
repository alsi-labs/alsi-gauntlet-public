# Open-Weight Commercial VLA Benchmark — Full Evaluation & Fine-Tuning Protocol (`v4.6.0`)

*(Renamed from "ALSI VLA Arena: US vs. China" to a neutral technical benchmark title in `v4.6.0`.)*

---

## 1. Benchmark Scope & Commercial IP Governance

Every foundation model and baseline evaluated in this benchmark uses **commercially permissive open-weight licenses (`Apache-2.0` / `MIT` / `BSD-3-Clause`)** — strictly excluding `GPL-3.0` and `CC-BY-NC` models or datasets.

| Model | Organization / Upstream Repo | License | Base Checkpoint / Hub ID | Action Interface |
| :--- | :--- | :--- | :--- | :--- |
| **$\pi_{0.5}$** | Physical Intelligence (`Physical-Intelligence/openpi`) | Apache-2.0 | `lerobot/pi05_base` (mirror `gs://openpi-assets/checkpoints/pi05_base`, tokenizer `unsloth/gemma-2b`) | Flow-matching action chunking |
| **GR00T-N1.7-3B** | NVIDIA Robotics (`NVIDIA/Isaac-GR00T`) | Apache-2.0 | Official NVIDIA Isaac-GR00T N1.7-3B base checkpoint | Diffusion / flow-matching VLA |
| **XR-1** | Open-X-Humanoid (`Open-X-Humanoid/XR-1`) | Apache-2.0 | Open-X-Humanoid XR-1 Stage-2/3 adapter | Multi-modal VLA action head |
| **SmolVLA (450M)** | HuggingFace LeRobot (`huggingface/lerobot`) | Apache-2.0 | `lerobot/smolvla_base` (SigLIP vision + 450M VLM + flow expert) | Receding-horizon action chunks |
| **ACT-Tactile** *(Compact Specialist Ceiling)* | HuggingFace LeRobot (`huggingface/lerobot`) | Apache-2.0 | Trained from scratch on task demonstrations (ResNet/ViT + CVAE transformer) | Temporal-ensembled action chunking |

---

## 2. Sealed Evaluation Suites & Seed Governance

Zero training-seed leakage is enforced programmatically (`assert set(train_seeds).isdisjoint(sealed_eval_seeds)`):

1. **`P1B_E1E_VLA_OOD` (ALOHA 14-DoF Bimanual Monocular RGB + Language + Active Distractor):**
   - **Sealed evaluation seeds (`n = 50`):** `[75001..75491]` (`25` `ood_compositional` + `25` `ood_openvocab`).
   - **Observations:** Overhead RGB camera (`observation.images.top`, `480x640`) + 14-DoF proprioceptive joint state (`observation.state`) + natural-language instruction string. Zero privileged object coordinates.
   - **Example sealed prompts:**
     - Compositional OOD: *"Pick up the blue cube with the right arm and transfer it to the left gripper."*, *"Lift the green block with the right hand and pass it to the left arm."*
     - Open-vocabulary OOD: *"Take the scarlet cube with the right gripper and hand it cleanly to the left gripper."*, *"Select only the crimson cube, lift it with the right arm, and pass it to the left gripper."*
   - **Pass criterion:** `>= 25` consecutive aerial handoff steps (`r4`), target end height `>= 0.14 m`, zero distractor lift (`disp <= 0.04 m`), zero single-step object teleport (`<= 0.025 m`), `gravity == -9.81 m/s^2`, `neq == 0`.
   - **Suite Threshold:** `>= 50%` (`25/50`) to pass threshold. **Current status:** **BELOW THRESHOLD** (best single model `10/50 = 20.0%` nominal, `11/50 = 22.0%` DR-stress — transparently published as an open monocular VLA frontier, never labeled as passed/certified).

2. **`V3_DEX_FR3_ORCAHAND_TACTILE` (Franka FR3 + 5-Finger ORCA Hand v2 Tactile Manipulation):**
   - **Sealed evaluation seeds (`n = 50`):** `[81001..81491]` (and Extreme Visual DR `[105001..105100]`).
   - **Observations:** Multi-view RGB + joint proprioception + real `8x8` fingertip tactile normal-force maps (`0` welds, `neq == 0`).
   - **Pass criterion:** Clean grasp, transport, placement, and retreat without interpenetration or object teleport.

---

## 3. Three Evaluation Regimes

| Regime | Seeds | Perturbations Applied |
| :--- | :--- | :--- |
| **Nominal (`n=50`)** | Sealed nominal OOD seeds | Standard unseen object/color/pose OOD splits. |
| **DR Stress (`n=50`)** | Identical sealed seeds | Stochastic 1–2 control-frame FIFO latency + $\pm 20\%$ object mass & surface friction shift. |
| **Extreme Visual DR (`n=50`, `v4.5`)** | Fresh sealed seeds `[105001..105100]` | Deterministic locked judge pipeline (`apply_extreme_visual_dr_v45`): affine camera jitter ($\pm 6\,\text{px}$, $\pm 2^\circ$, $\pm 1\,\text{px}$ per-step vibration), directional illumination gradient + Gaussian shadow band (strength `0.18–0.45`), brightness `0.55–1.45`, contrast `0.70–1.35`, RGB color-temperature shift, 10 unseen table surface textures, peripheral OOD corner clutter patch (`6–11%`), and CMOS Gaussian noise (`std 3–10/255`). |

---

## 4. Fine-Tuning Protocol & Single-Seed Disclosure

- **Hardware & Precision:** NVIDIA A100 80GB (`BF16`, `EMA` weights, checkpoint selection strictly on disjoint `dev` validation seeds — zero peeking at sealed test seeds).
- **Phase-Weighted Sampling (`v4.5`):**
  - `P1B`: `APPROACH 1.8x`, `ALIGN_DESCEND 2.2x`, `GRASP_LIFT 2.4x`, `TRANSIT_MEET 3.4x`, `HANDOFF_RELEASE 4.5x`, `TERMINAL_HOLD 1.2x` (+ initial frames `<= 24` floor `3.2x`).
  - `V3_DEX`: `APPROACH/GRASP 1.2x`, `LIFT/TRANSPORT 1.5x`, `PLACE/RELEASE/RETREAT 3.5x`.
- **Visual Augmentation:** GPU-accelerated envelope covering exact locked-judge Extreme Visual DR parameters with strict `hue = 0` preservation (so color-conditioned prompts remain semantically valid).
- **Single-Seed Disclosure:** Each model-suite checkpoint (`s2026`) was fine-tuned with **1 training seed**. All `n = 50` evaluation results are therefore **exploratory benchmarks** with wide Wilson 95% confidence intervals ($\pm 6$ to $\pm 13.5$ pp); none of the $m = 21$ pairwise v4-vs-v4.5 shifts survive Holm-Bonferroni or Benjamini-Hochberg multiplicity correction at $\alpha = 0.05$ (see `docs/STATISTICAL_METHODOLOGY.md` and `results/fortress_v45/STATISTICAL_RIGOR_AUDIT_v46.json`).

---

## 5. Complete Verified Results (`n = 50` Exploratory, 95% Wilson CIs)

| Suite | Model | Nominal `v4` → `v4.5` | DR Stress `v4` → `v4.5` | Extreme Visual DR `v4` → `v4.5` | ExDR Distractor Lift | ExDR Phys OK | GPU p50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `P1B` | $\pi_{0.5}$ | 2/50 (4%) → 4/50 (8%) | 1/50 (2%) → 0/50 (0%) | 1/50 (2%) → 5/50 (10%) | 8% | 50/50 | 9.5 ms |
| `P1B` | GR00T-N1.7-3B | **10/50 (20%)** → 7/50 (14%) | **11/50 (22%)** → 2/50 (4%) | 1/50 (2%) → 3/50 (6%) | 4% | 50/50 | 11.0 ms |
| `P1B` | XR-1 | 2/50 (4%) → 1/50 (2%) | 2/50 (2%) → 0/50 (0%) | 3/50 (6%) → 1/50 (2%) | 10% | 50/50 | 1.9 ms |
| `P1B` | SmolVLA (450M) | 4/50 (8%) → 1/50 (2%) | 3/50 (6%) → 0/50 (0%) | 0/50 (0%) → 0/50 (0%) | 8% | 50/50 | 6.8 ms |
| `V3_DEX` | $\pi_{0.5}$ | 25/50 (50%) → 23/50 (46%) | **29/50 (58%)** → **29/50 (58%)** | **36/50 (72%)** → 33/50 (66%) | 0% | 48/50 | 8.7 ms |
| `V3_DEX` | XR-1 | **30/50 (60%)** → 17/50 (34%) | 27/50 (54%) → 15/50 (30%) | 11/50 (22%) → 23/50 (46%) | 0% | 49/50 | 1.0 ms |
| `V3_DEX` | GR00T-N1.7-3B | 4/50 (8%) → 13/50 (26%) | 1/50 (2%) → 5/50 (10%) | 1/50 (2%) → 2/50 (4%) | 0% | 49/50 | 10.2 ms |
| `V3_DEX` | ACT-Tactile *(Ref)* | **46/50 (92%)** *(ceiling)* | — | — | 0% | 50/50 | — |

Exact checkpoint SHA-256 digests and per-episode telemetry live in `results/fortress_v45/cert_v45_pilar3a_vla_extreme_dr.json` and the Hugging Face Parquet dataset `alsi-labs/alsi-apex-v45-benchmark`.
