# ALSI Labs Verification Architecture (`v4.6.1`)

This document describes the engineering architecture of **ALSI Gauntlet Public (`v4.6.1`)** — an open, reproducible pre-certification CI/CD verification layer for robotics AI policies.

---

## 1. System Overview

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ 1. POLICY & ADAPTER INPUT                                                  │
│    • Frozen ONNX policy + optional adapter_spec.yaml (obs/act mapping)     │
│    • Pinned Docker (15/15 ONNX suites) / GitHub Action / Live Ed25519 API  │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 2. MULTI-FAMILY PHYSICS & PERTURBATION STRESS ENGINE (neq = 0)             │
│    • Family 1 (SolverMuJoCo lineage): MuJoCo 4.2, Newton MJWarp, Steel     │
│    • Family 2 (Independent Taichi impulse): Genesis 1.7                    │
│    • Family 3 (Bullet 3.x LCP): PyBullet 50/50 validated on M1 Drone only  │
│    • 500-Ep Simulated Perturbation Stress (T1 motor, T2 lag, T3 μ, T4+40%) │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 3. STATISTICAL RIGOR & STANDARDS ALIGNMENT                                 │
│    • Exact Wilson 95% CIs + Holm-Bonferroni / BH-FDR multiple-testing      │
│    • Unified Gate: >= 70% OOD pass rate AND 100% real-physics compliance   │
│    • Simulation pre-screening aligned with UL 3115 AI safety pillars,      │
│      ISO 10218-1/-2, ISO/TS 15066, and ISO 25785-1 (Draft)                 │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 4. TAMPER-EVIDENT CRYPTOGRAPHIC AUDIT TRAIL                                │
│    • 60 cumulative SHA-256 protocol locks + 7,850 Parquet episode logs     │
│    • Live & offline Ed25519 signatures (alsi-ed25519-17ca6f57b5eb0123)     │
│    • Verified RFC 3161 .tsr timestamped Git release manifest               │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Repository Directory Layout

| Path | Purpose |
|---|---|
| `judge/` | Sealed evaluation protocol specs & `GAUNTLET_LOCK.sha256` (v4.6.1 sanitized) |
| `repro/` | Runnable MuJoCo + ONNX reproduction harness (`run_suite.py` covering **15/15 ONNX suites**: `S01, S02, S03, S05, S06, S07–S16`), `adapter_spec.example.yaml`, open-license MJCF scenes, and `pybullet_adapter_prototype.py` |
| `keys/` | Pinned Ed25519 public key (`alsi-signing-key.pub`), FreeTSA public CA/TSA certs, signed `RELEASE_MANIFEST_v4.6.1.sha256`, detached `.sig`, and RFC 3161 `.tsr` |
| `results/` | 40 Ed25519-signed JSON certificates across all waves + `STATISTICAL_RIGOR_AUDIT_v46.json` + `pybullet_third_family_prototype.json` (`50/50`) |
| `docs/` | `ALSI_Labs_Technical_Report_v4.6.1_2026.pdf`, `STANDARDS_MAPPING.md`, `STATISTICAL_METHODOLOGY.md`, `MULTI_ENGINE_HONESTY_AND_AUTOPSY.md`, `VLA_BENCHMARK_PROTOCOL.md` |
| `hardware/so101/` | Mock-verified SO-101 hardware bridge (`deploy_s07_physical.py`), 50-ep physical TRL 4→5 protocol, and Sim-vs-Real gap template |
| `.github/actions/alsi-certify/` | Reusable GitHub Action for automated `>= 50`-episode CI regression gating |
| `tests/` | Automated release integrity, SHA-256 lock, pinned Ed25519 (`cryptography` + OpenSSL), RFC 3161 `.tsr`, tamper-rejection, and privacy/hygiene tests |

---

## 3. TRL Scope & Cryptographic Boundaries

- **Strictly TRL 4 (simulation-validated):** All simulation benchmarks in this repository remain classified at **TRL 4** until physical hardware-in-the-loop (HIL) validation is completed on assembled hardware (`hardware/so101/SO101_PHYSICAL_PROTOCOL.md`).
- **Pre-Certification Layer, Not an Accredited NRTL:** ALSI Labs provides reproducible software stress verification aligned with published UL 3115 AI safety pillars (robustness, reliability, lifecycle traceability), ISO 10218, ISO/TS 15066, and ISO 25785-1 (Draft) ahead of accredited physical certification.
- **Ed25519 & SHA-256 Scope:** Cryptographic digests and signatures guarantee **tamper-evidence and authorship of the evaluation record only** — they do not guarantee physical robot safety.
