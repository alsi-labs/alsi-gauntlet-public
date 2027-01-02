# Release Notes — ALSI Gauntlet Public `v4.6.0`

**Release Date:** January 2, 2027  
**Tag:** `v4.6.0`  
**Maturity Scope:** Strictly **TRL 4 (simulation-validated)**

`v4.6.0` is an audit-driven engineering hardening release addressing external review findings across security/privacy, honest scientific framing, real Ed25519 cryptography, reproducible Docker execution, statistical multiple-testing discipline, standards traceability, and physical hardware transition planning.

---

## What Changed in `v4.6.0`

### 1. Security, Privacy & Sanitized Re-Seal (`P0`)
- Purged plaintext personal email addresses from repository history and replaced integrity assertions in `tests/test_release_integrity.py` with opaque SHA-256 checks + generic home-path / internal-handle guards.
- Sanitized all `judge/` files and `results/` JSONs (removing local workstation home paths and internal agent handles), re-sealed `judge/GAUNTLET_LOCK.sha256` transparently with full hash mapping in `CHANGELOG.md`.

### 2. Honest Scientific Terminology & Unified Pass Gate (`P1`)
- Established one explicit pass criterion across all 16 suites (`>= 70.0%` OOD pass rate AND `100.0%` real-physics compliance): **15/16 Passed Threshold** (`1,803/1,900 = 94.9%` ONNX) and **1/16 Below Threshold** (`S04` Open-Weight Commercial VLA, peak `10/50 = 20.0%`).
- Unified TRL labeling across every artifact to **TRL 4 (simulation-validated)** until physical SO-101 hardware evaluation completes.
- Aligned NVIDIA Inception phrasing (`Member of NVIDIA Inception`), replaced `tamper-proof` with `tamper-evident`, clarified self-evaluation by ALSI Labs, renamed `Real-World Torture Test` to `Simulated Perturbation Stress Test`, and renamed `US vs. China VLA Arena` to **Open-Weight Commercial VLA Benchmark**.
- Recompiled the 10-page single-column Technical Report PDF (`docs/ALSI_Labs_Technical_Report_v45_2026.pdf`) eliminating mixed-column parser artifacts and broken URL wraps.

### 3. Real Ed25519 Cryptography & RFC 3161 Timestamping (`P2`)
- Generated offline Ed25519 signing key (`key_id: alsi-ed25519-17ca6f57b5eb0123`), published public key at `keys/alsi-signing-key.pub` and `https://alsilabs.com/.well-known/alsi-signing-key.pub`.
- Signed all `39/39` JSON certificates, added `verify_cert.py` (with `cryptography` and `openssl` backends + tamper-rejection tests in `make check`), and anchored `keys/RELEASE_MANIFEST_v4.6.0.sha256` with detached Ed25519 signature + RFC 3161 `.tsr` token.

### 4. Real Reproducibility, Docker, GitHub Action & HF Parquet (`P3`)
- Published runnable MuJoCo + ONNX reproduction harness (`repro/run_suite.py`, suites `S07`–`S16`), pinned `Dockerfile`, `repro/adapter_spec.example.yaml`, CI workflow running live MuJoCo+ONNX tests, and reusable `.github/actions/alsi-certify/action.yml`.
- Published `7,810` real per-episode rows in Apache Parquet format to `huggingface.co/datasets/alsi-labs/alsi-apex-v45-benchmark`.

### 5. Statistical Power, Multiple-Testing Correction & Multi-Family Honesty (`P4`)
- Published `results/fortress_v45/STATISTICAL_RIGOR_AUDIT_v46.json` & `docs/STATISTICAL_METHODOLOGY.md`:
  - `n=500` Perturbation Stress (`m=4`): `4/4` survive Holm-Bonferroni (`p_holm <= 0.0153`; 1 training seed disclosed).
  - `n=50` Open-Weight VLA (`m=21`): `0/21` survive Holm-Bonferroni (`p_holm >= 0.308`) or BH-FDR (`q_bh >= 0.130`) — all small-sample multiplicative headlines retired.
- Clarified **4 backends across 2 independent rigid-body physics families** (`MuJoCo/Newton/SolverSteel` + `Genesis 1.7`) with full 8-cell failure autopsy (`docs/MULTI_ENGINE_HONESTY_AND_AUTOPSY.md`) and added a genuine **3rd independent family CPU prototype** (`repro/pybullet_adapter_prototype.py` — `10/10 PASS` on `M1` Drone, `p50=0.011 ms`).
- Added `docs/STANDARDS_MAPPING.md` (`ISO 10218-1/-2`, `ISO/TS 15066`, `UL 3115`, draft `ISO 25785-1`) with explicit non-coverage boundaries.

### 6. SO-101 Physical Protocol (`TRL 4 -> TRL 5`, `P6`)
- Published `hardware/so101/SO101_PHYSICAL_PROTOCOL.md`, `SIM_VS_REAL_REPORT_TEMPLATE.md`, and mock-verified `deploy_s07_physical.py` (`p50=0.0845 ms`, automatic torque-disable on exit).
