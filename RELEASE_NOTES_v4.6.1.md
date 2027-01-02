# Release Notes — ALSI APEX `v4.6.1` (2027-01-02)

`v4.6.1` closes every finding from two independent external engineering & cryptographic audits across `certify.alsilabs.com`, `alsilabs.com`, `alsi-gauntlet-public`, and `huggingface.co/alsi-labs`.

## Key Engineering Upgrades (`v4.6.0 -> v4.6.1`)

1. **Live Ed25519 Signing on `https://certify.alsilabs.com` + Hardened `verify_cert.py`:**
   - Deployed real live **Ed25519** signing (`alsi-ed25519-17ca6f57b5eb0123`) on both `POST /api/v1/demo/certify` and `POST /api/v1/certify/upload` using GCP Secret Manager (zero private keys in git or Docker images).
   - Retired all legacy non-asymmetric SHA-256 seal labels and added explicit `certification_level: "demo"` + Unicode-NFC canonicalization spec in JSON responses.
   - Hardened `verify_cert.py` with pinned official public key SHA-256 (`a71606d565aefc9c38a3ca0c4d2df6454950121f324afbd42a2b38b18358fafd`, overridable only with `--allow-unpinned-key`), strict 44-byte RFC 8410 SPKI DER OID validation, Unicode NFC canonicalization, OpenSSL fallback `"Signature Verified Successfully"` stdout enforcement, live `certify.alsilabs.com` validation, and cryptographic RFC 3161 `.tsr` verification (`openssl ts -verify`).

2. **Full 15/15 ONNX Suite Reproducibility & Docker CI:**
   - Expanded `repro/run_suite.py` from `10` suites (`S07–S16`) to all **`15/15` ONNX control & dexterous suites** by adding **`S01` (P2B G1 Heavy Loco-Manip), `S02` (Unitree G1), `S03` (Unitree Go2), `S05` (Franka FR3 + ORCA Hand v2), and `S06` (3-AGV Logistics Cell)** with 100% open-licensed (`Apache-2.0` / `MIT` / `BSD-3-Clause`) MJCF scenes and environments.
   - Added `--compare-published` envelope verification, expanded `.github/workflows/verify-locks.yml` to run `S02` (G1) and `S03` (Go2) in `repro-physics-ci`, and added `docker-repro-ci` building `alsi/gauntlet:4.6.1` and running real physics suites inside the container.

3. **Exact `7,850`-Row Parquet Reconciliation & Renamed Technical Report `v4.6.1`:**
   - Synchronized PyBullet 50-episode validation (`50/50 PASS` on M1 Drone only, `p50 = 0.0106 ms`) across `main`, Hugging Face Parquet (`6,000 + 400 + 1,400 + 50 = 7,850` exact rows), web, `/brief`, and `docs/ALSI_Labs_Technical_Report_v4.6.1_2026.pdf`.
   - Fixed Eq. 1 single-proportion Wilson citation separation from pairwise Newcombe-Wilson [3], clarified `2,000 nominal + 2,000 stress = 4,000 total`, documented the `347/350` legacy wave breakdown, cleaned Table 7 artifact labels, disclosed reference CPU (`Intel Core 3 100U` `< 0.50 ms` local vs `< 1.0 ms p95` portable cross-CPU target), and standardized `ISO 25785-1 (Draft)` + *"aligned with published UL 3115 AI safety pillars (robustness, reliability, lifecycle traceability)"*.

4. **Clean Git History Purge & Synchronized Signed Release Manifest:**
   - Purged all legacy workstation home paths and internal workflow handles across full Git history, verified empty via `git log -p --all`, and anchored `v4.6.1` with a freshly signed `keys/RELEASE_MANIFEST_v4.6.1.sha256` + Ed25519 `.sig` + RFC 3161 `.tsr`.

## Scope Notice
All evaluations remain strictly **TRL 4 (simulation-validated)** and **self-evaluated by ALSI Labs LLC**. SHA-256 digests, Ed25519 signatures, and RFC 3161 timestamps verify record integrity and authorship only — not guaranteed physical robot safety or accredited third-party certification.
