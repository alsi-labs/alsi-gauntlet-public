# Robotics Safety Standards Mapping & Explicit Scope Boundaries (`v4.6.1`)

> **Critical Regulatory Disclaimer:** ALSI Labs LLC is **not** a Nationally Recognized Testing Laboratory (NRTL) or an accredited certification body (such as UL Solutions, TÜV SÜD, or Intertek). ALSI Labs provides an **open, reproducible, tamper-evident pre-certification simulation & CI/CD verification layer** designed to help robotics engineering teams detect policy regressions, solver overfitting, and constraint violations *before* physical bench testing and formal third-party conformity assessment.

---

## 1. Metric-to-Standard Engineering Mapping

| Safety / Evaluation Standard | Scope of Standard | Relevant ALSI Labs Simulation Metrics (`TRL 4`) | What ALSI Simulation Helps Prepare Today | What ALSI Simulation **DOES NOT** Cover |
| :--- | :--- | :--- | :--- | :--- |
| **ISO 10218-1:2025 & ISO 10218-2:2025** *(Industrial Robots & Robot System Integration)* | Mechanical, kinematic, safeguarding, workspace, and integration safety requirements for industrial manipulators and workcells. | • Joint torque & velocity envelope checks (`M6 UR10e`, `G1`, `M2 dVRK`)<br>• Workspace collision / obstacle clearance (`S06 3-AGV`, `S08–S15`)<br>• Zero artificial constraints (`neq == 0`) & finite-step continuity<br>• Reproducible regression logs with SHA-256 + Ed25519 audit trail | Pre-integration software regression gates for kinematics, collision avoidance, torque bounding, and deterministic CI evidence packages prior to workcell commissioning. | Physical E-stop circuits, Category 3 / PL d functional safety hardware, safety-rated monitored stop (SMS), light curtains, electrical/EMC compliance, or site risk assessment sign-off. |
| **ISO/TS 15066:2016** *(Collaborative Robots — Power & Force Limiting)* | Biomechanical force/pressure thresholds and speed-and-separation monitoring for human-robot collaborative contact. | • Contact normal force caps (`M5` force-limited pick, `M8` clinical torque $\le 120\,\text{N}\cdot\text{m}$, `S05` tactile normal forces)<br>• Perturbation stress tests (`T1` $-20\%$ actuator fault, `T2` $20\text{–}60\,\text{ms}$ latency, `T4` $+40\%$ unexpected load)<br>• Unintended distractor contact/lift tracking (`P1B`, `S07`) | Early detection of force spikes, delayed braking under fieldbus jitter, or unintended object/human-zone contact in simulation before physical force-gauge bench trials. | Physical biofidelic pressure/force measurement (ISO/TS 15066 Annex A impactor testing), skin/padding compliance, certified torque-limiting firmware, or human clinical validation. |
| **UL 3115** *(Aligned with published UL 3115 AI safety pillars: robustness, reliability, lifecycle traceability)* | Published AI/VLA robotics safety evaluation pillars covering behavioral reliability, OOD robustness, and lifecycle traceability ahead of formal UL Solutions assessment. | • Sealed unseen OOD seed splits (`set(train).isdisjoint(eval)`)<br>• Open-Weight Commercial VLA Benchmark (`P1B`, `V3_DEX`) under nominal, DR-stress, and extreme visual perturbation<br>• Multi-family solver sensitivity checks (2 independent families: `MuJoCo/Newton/SolverSteel` + `Genesis`, plus `PyBullet` 50/50 on M1 Drone only)<br>• Ed25519-signed tamper-evident evaluation bundles & 7,850 per-episode Parquet logs | Continuous simulation pre-screening aligned with published UL 3115 AI safety pillars (robustness, reliability, lifecycle traceability), structured OOD failure-mode autopsies, and deterministic CI artifacts ahead of accredited lab evaluation. | Accredited third-party UL 3115 certification, physical laboratory evaluation, hardware-in-the-loop environmental qualification, or UL Mark issuance. |
| **ISO 25785-1 (Draft)** *(Safety Requirements for Dynamically Stable Industrial Mobile Robots — Legged & Humanoid)* | Emerging draft international standard addressing dynamic balance, fall mitigation, push recovery, payload stability, and actuator-fault resilience for bipedal humanoids and quadrupeds. | • Push recovery & balance retention (`S01 P2B`, `S02 G1`, `S03 Go2`: `upvector_z`, `pelvis_z`, lateral pushes `40–139 N`)<br>• Fall-to-stand recovery (`P2A` supine/prone/lateral get-up)<br>• Perturbation stress (`T1` $-20\%$ motor degradation, `T2` $20\text{–}60\,\text{ms}$ latency, `T3` ice $\mu=0.25$ / rubber $\mu=1.60$, `T4` $+40\%$ payload)<br>• Single-thread ONNX CPU latency profiling (`< 0.50 ms` p95 on reference `Intel Core 3 100U`; portable cross-CPU target `< 1.0 ms` p95 at 50 Hz) | Quantifying balance failure boundaries, exposing latency-induced falls (e.g., P2B `0/100` under $20\text{–}60\,\text{ms}$ delay), and documenting statistical failure rates ($n=500$, Wilson 95% CIs) before real-robot fall-arrest testing. | Physical hardware fall-zone containment, battery/thermal runaway safety, real actuator saturation/overheating, floor-surface certification, or final ISO 25785-1 conformance (standard itself remains in draft stage). |

---

## 2. Explicit Scope Boundary Summary

| Dimension | Covered by ALSI Labs (`v4.6.1`, TRL 4) | Outside Scope (Requires Hardware / NRTL) |
| :--- | :---: | :---: |
| Deterministic OOD policy evaluation in simulation (15/15 ONNX suites reproducible in Docker) | **Yes** | — |
| Multi-family rigid-body contact cross-check (2 independent families: `MuJoCo/Newton/SolverSteel` + `Genesis`; plus `PyBullet` 50/50 on M1 Drone only) | **Yes** | — |
| Cryptographic record integrity & authorship (`SHA-256` + live/offline `Ed25519` + RFC 3161 `.tsr`) | **Yes** | — |
| Statistical intervals (Wilson 95% CI, power analysis, Holm-Bonferroni / BH-FDR) | **Yes** | — |
| Physical hardware-in-the-loop (HIL) validation (`TRL 5+`) | *Protocol published for SO-101; hardware execution pending* | **Required** |
| Functional electrical safety (`IEC 61508` / `ISO 13849 PL d / SIL 2`) | **No** | **Required** |
| Accredited regulatory certification (`UL`, `CE`, `NRTL`) | **No** | **Required** |

---

## 3. Cryptographic Scope Notice

As documented in `verify_cert.py` and embedded in every signed JSON certificate: **SHA-256 hashes and Ed25519 signatures verify integrity, provenance, and tamper-evidence of the evaluation record only; they do not prove physical robot safety or replace physical hardware verification and accredited certification.**
