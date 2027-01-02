# System Architecture — ALSI Labs Sim2Real Verification Standard (ALSI APEX v4.5)

This document defines the engineering architecture, trust boundaries, anti-cheat invariants, and cryptographic verification pipeline published in `alsi-gauntlet-public`.

---

## 1. Design Philosophy (Why Cryptographic Verification?)

Most robotics benchmarks suffer from four silent failure modes:
1. **Judge Drift:** Evaluation thresholds, termination bounds, or contact parameters are subtly relaxed during iteration.
2. **Seed Leakage:** Policies are selected or tuned directly on evaluation seeds instead of disjoint validation domains.
3. **Physics Cheating:** Kinematic welds (`neq > 0`), object teleportation, privileged ground-truth state leakage to the actor, or unrealistic solver damping inflate success metrics.
4. **Single-Simulator Overfitting:** Policies exploit contact quirks of a single physics engine and collapse zero-shot under another solver or real-world actuator/latency faults.

ALSI Labs resolves all four failure modes through a strict **Seal-Before-Train** architecture.

---

## 2. High-Level Pipeline Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                     PHASE 0: IMMUTABLE SEALING (BEFORE TRAINING)             │
│  Judge Harness + Scene XML + Disjoint OOD Seed Domain  ──▶  SHA-256 Lock     │
│  (Zero edits permitted once sealed; verified on every run & CI push)         │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                     PHASE 1: ISOLATED TRAINING & DEV SELECTION               │
│  • Training seeds: strictly disjoint (e.g., [10001..25000])                  │
│  • Dev selection:  disjoint validation split (zero peeking to sealed OOD)    │
│  • Commercial IP:  100% GREEN licenses (MIT / Apache-2.0 / BSD-3-Clause)     │
│  • Export format:  Frozen ONNX (CPU OMP_NUM_THREADS=1) or Apache-2.0 VLA     │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│               PHASE 2: INDEPENDENT SEALED EVALUATION & MULTI-ENGINE          │
│  • Single-thread deterministic CPU ONNX execution (< 0.50 ms p95 target)     │
│  • Zero-shot transfer across 4 independent physics engines (zero retrain):   │
│      1. MuJoCo 4.2 (C float64)        3. NVIDIA Newton / MuJoCo-Warp         │
│      2. Genesis 1.7                   4. Skild AI SolverSteel                │
│  • 500-episode Real-World Torture Test (5 failure modes, Wilson 95% CI)      │
│  • Physical invariants enforced per substep: neq=0, jump/penetration caps    │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│           PHASE 3: VISUAL AUDIT + CRYPTOGRAPHIC RECEIPT + LIVE CLOUD         │
│  • Mandatory frame-by-frame visual QA strips (2x3) — zero fake motion        │
│  • Canonical JSON certificate + SHA-256 digest + Newcombe-Wilson CI stats    │
│  • Public verification: bash verify_locks.sh  |  https://certify.alsilabs.com│
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Six-Wave Verification Lineage (`60/60` Immutable SHA-256 Locks)

| Wave | Scope | Sealed Lock Manifest(s) | Lock Count | Disjoint OOD Seed Domain |
| :---: | :--- | :--- | :---: | :--- |
| **1** | Core Robotics (`alsi-baseline-v1`) | `PROTOCOL_LOCK.sha256`, `E1C_PROTOCOL_LOCK.sha256` | `7` | `[70001..70999]` |
| **2** | Adversarial Stress Frontier (`ALSI Gauntlet v2`) | `judge/GAUNTLET_LOCK.sha256` | `8` | `[71001..75999]` |
| **3** | Quad-Engine + 5-Finger Tactile + Warehouse (`Vanguard v3`) | `results/vanguard_v3/VANGUARD_LOCK.sha256` | `5` | `[81001..83999]` |
| **4** | 9-Industry Commercial Hub (`Multisector Hub`) | `results/multisector/MULTISECTOR*_LOCK.sha256` (4 files) | `22` | `[91001..99999]` |
| **5** | Open Hardware + Full Fleet (`SO-101` + `Fleet Apex v4`) | `APEX_SO101_LOCK.sha256` (4) + `FLEET_V4_LOCK.sha256` (8) | `12` | `[95001..99999]` |
| **6** | Institutional Fortress (`ALSI APEX v4.5`) | `results/fortress_v45/FORTRESS_V45_LOCK.sha256` | `6` | `[100001..109999]` |
| **Total** | **All 6 Audited Waves** | **Verified by `bash verify_locks.sh` & CI** | **`60`** | **Strictly Disjoint** |

---

## 4. Physical Anti-Cheat Contract (Enforced Per Episode)

Every certified policy must pass all invariants simultaneously:
- **Zero Kinematic Welds (`neq == 0`):** Grasping and load carrying rely strictly on frictional contact dynamics.
- **Teleport / Jump Guards:** Maximum per-step and per-substep rigid-body displacement bounds detect physics explosions or synthetic resets.
- **Contact Penetration Monitoring:** Non-trivial interpenetrations trigger automatic episode disqualification (e.g., 1/4,000 G1 impact fall in Torture Test and 9/600 V3_DEX multi-finger Extreme DR penetrations are auto-disqualified and disclosed verbatim).
- **Zero Privileged Actor Observations:** Actors consume only onboard proprioception, contact/tactile arrays (`6×8×8` on ORCA Hand v2), or RGB cameras — never world-frame oracle object coordinates.
- **Deterministic Edge Runtime Contract:** Single-threaded CPU ONNX Runtime (`OMP_NUM_THREADS=1`, `intra_op=1`, `inter_op=1`) with p95 latency strictly below `0.50 ms` (measured `0.0061–0.2727 ms` across all 15 certified ONNX policies).

---

## 5. Multi-Engine Portability Classification

When evaluating frozen ONNX weights (`obs0_diff = 0.0`) across `MuJoCo 4.2`, `Genesis 1.7`, `NVIDIA Newton MJWarp`, and `Skild SolverSteel`, every `(platform, engine)` cell is graded under three explicit, non-padded verdicts:
1. **`Zero-Shot`:** Frozen policy passes the sealed task gate natively in that physics engine (`20/28` cells in APEX v4.5).
2. **`Kinematic Parity*`:** Stable closed-loop control with matching observations, while strict full-cycle score falls below 50% due to a documented contact-model discrepancy (`4/28` cells).
3. **`Solver Limit†`:** Documented physics-engine limitation (e.g., Go2 sphere-foot contact inversion in Newton 1.10 MJWarp, or FR3+ORCA 5-finger tactile array fidelity outside MuJoCo; `4/28` cells).

---

## 6. Live Serverless Verification Architecture (`ALSI Certify Cloud`)

`https://certify.alsilabs.com` exposes the same MuJoCo C float64 + single-thread ONNX verification engine publicly:
- **Edge Layer:** Cloudflare Worker (`alsi-certify-proxy`) enforcing HTTPS, strict CORS/CSP headers, and zero impact on main domain DNS/mail routing.
- **Compute Layer:** Google Cloud Run (`minScale=0`, scale-to-zero) running FastAPI + MuJoCo C + ONNX Runtime CPU (`118` mapped commercial robot adapters, `15` live executable ONNX policies).
- **Security & Integrity:** Per-IP sliding-window rate limiting (`HTTP 429`), request payload cap (`HTTP 413`), canonical JSON SHA-256 sealing, and live single-bit tamper detection (`POST /api/v1/verify`).

---

## 7. TRL Boundary & Radical Honesty

All simulation benchmarks in this repository remain strictly capped at **TRL 4.0** until validated on physical hardware-in-the-loop (HIL) rigs in Columbus, Ohio. The Apache-2.0 **SO-101 Camera-Ready** package provides a TRL-6-ready software deployment bridge (verified end-to-end in software dry-runs and unit tests) whose physical bench execution is explicitly tracked as the next hardware milestone.
