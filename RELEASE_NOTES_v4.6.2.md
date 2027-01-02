# ALSI APEX `v4.6.2` — RFC 8785 (JCS) Cross-Language Signatures, 9-Suite Push + Nightly 15-Suite CI & Multi-Engine Live Sandbox

**Release Date:** January 2, 2027  
**Entity:** ALSI Labs LLC (Columbus, Ohio · Charter `#5725287` · Member of NVIDIA Inception)  
**Tag & Main Parity:** `main == v4.6.2` (immutable manifest `keys/RELEASE_MANIFEST_v4.6.2.sha256` + Ed25519 `.sig` + FreeTSA RFC 3161 `.tsr`)  
**TRL Status:** Strictly **`TRL 4 (simulation-validated)`** (physical dual-arm `SO-101` `TRL 5` study protocol sealed and ready for Q1 2027 hardware execution)

---

## Highlights (`v4.6.1 -> v4.6.2`)

1. **RFC 8785 (JCS) Canonicalization Across Python, Node.js & Go:**
   - Zero-dependency RFC 8785 canonicalizer (`rfc8785_jcs.py`) deployed identically across `verify_cert.py`, `scripts/sign_certificates.py`, all **40/40** repo certificates, and live **`https://certify.alsilabs.com`**.
   - Embeds `"canonicalization": "RFC8785-JCS"` inside the signed payload under domain separator `ALSI-CERT-ED25519-JCS-V2:` so `1.0` vs `1`, `-0.0` vs `0`, key ordering, whitespace, and Unicode re-serialization verify identically across **Python, Node.js (`tests/jcs_cross_lang/verify_jcs.mjs`), and Go (`tests/jcs_cross_lang/verify_jcs.go`)**.
   - Backward-compatible with legacy `v4.6.0`/`v4.6.1` certificates (emitting an explicit `LEGACY_SCHEMA_WARNING`).
2. **Expanded CI Coverage (9-Suite Push + Nightly 15-Suite `n=50`):**
   - `verify-locks.yml` now tests Python + Node.js + Go JCS verification, runs **9 suites per push** (`S01, S02, S03, S05, S06, S07, S08, S09, S16`, adding manipulation & logistics suites `S01, S05, S06, S07`), and builds/runs `alsi/gauntlet:4.6.2` Docker (`S03, S02, S05`).
   - New `nightly-15-suites.yml` executes all **15/15 ONNX suites × `n=50` = 750 episodes** daily with exact Wilson 95% CI artifact comparison against published certificates.
3. **Second Live Physics Engine & Explicit Demo Limits on `https://certify.alsilabs.com`:**
   - Selectable **`PyBullet` (`pybullet_3_x_featherstone`, Bullet 3.x Family 3)** alongside MuJoCo 4.2 on `m1-drone-6dof` for both `/api/v1/demo/certify` and `/api/v1/certify/upload`, retaining `certification_level: "demo"` and `LIVE QUICK-CHECK DEMO (3–5 eps — NOT a statistical certification)` disclosures plus Design Partner Pilot paths.
4. **Normalized Parquet Schema (`7,850` Rows) & Hugging Face Clarity:**
   - PyBullet rows normalized to `Family3_Bullet` / `pybullet_3_x_featherstone`; full 11-column schema documented in [`docs/PARQUET_SCHEMA.md`](docs/PARQUET_SCHEMA.md) & machine-validated in `tests/test_parquet_schema.py`.
   - Historical HF repository names (`alsi-apex-v45-benchmark`, `alsi-fleet-v45-onnx`) retained to preserve links, with explicit top-of-README `v4.6.2` content notices and `17 ONNX = 15 base + 2 Perturbation-DR variants` header explanation.
5. **Pilot, Investor & Physical `SO-101` TRL 5 Materials:**
   - Added sourced, factual [`docs/COMPETITIVE_LANDSCAPE.md`](docs/COMPETITIVE_LANDSCAPE.md) and finalized the `RFC 8785 JCS + Ed25519 + RFC 3161` publication workflow in [`hardware/so101/SO101_PHYSICAL_PROTOCOL.md`](hardware/so101/SO101_PHYSICAL_PROTOCOL.md).
   - Renamed legacy `co_auditor` → `reviewer_ref` in `judge/gauntlet_protocol_spec.json` (`d3635edc...`) with transparent lock audit in `CHANGELOG.md`.

---

## Independent Verification Commands

```bash
# 1. Verify all hashes in this release manifest
sha256sum -c keys/RELEASE_MANIFEST_v4.6.2.sha256

# 2. Verify detached Ed25519 signature over the release manifest
openssl pkeyutl -verify -pubin -inkey keys/alsi-signing-key.pub \
  -rawin -in keys/RELEASE_MANIFEST_v4.6.2.sha256 \
  -sigfile keys/RELEASE_MANIFEST_v4.6.2.sha256.sig

# 3. Verify RFC 3161 FreeTSA timestamp (.tsr)
python3 verify_cert.py --verify-tsr \
  keys/RELEASE_MANIFEST_v4.6.2.sha256 \
  keys/RELEASE_MANIFEST_v4.6.2.sha256.tsr

# 4. Run full local verification suite (locks + 40/40 Ed25519 JCS certs + Python/Node/Go + Parquet schema)
make check
```

> **Scope Reminder:** SHA-256 digests, RFC 8785 (JCS) Ed25519 signatures, and RFC 3161 timestamps prove **record integrity, authorship, and timestamp only** — they do not constitute accredited third-party physical safety certification.
