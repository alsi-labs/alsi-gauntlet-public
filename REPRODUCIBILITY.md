# Reproducibility & Independent Audit Guide

Any engineer, researcher, or technical diligence team can verify the cryptographic integrity and statistical validity of **ALSI APEX v4.5** locally in under 15 seconds using standard POSIX tools (`bash`, `sha256sum`, `python3` — zero third-party packages required).

---

## 1. Quickstart Verification (1 Command)

```bash
git clone https://github.com/alsi-labs/alsi-gauntlet-public.git
cd alsi-gauntlet-public
make check
```

Or run the verification script and test suite directly:

```bash
bash verify_locks.sh
python3 -m unittest discover -s tests -v
```

### What `make check` Verifies Automatically
1. **`judge/GAUNTLET_LOCK.sha256` (`8/8`):** Byte-for-byte SHA-256 verification of all sealed Gauntlet v2 judge scripts and protocol specs.
2. **Cross-Wave Integrity (`60/60` Locks):** Cross-checks embedded lock hashes and visual evidence strip SHA-256 digests across Gauntlet v2, Vanguard v3 (`5` locks), Multisector Hub (`22` locks), Fleet Apex v4 (`8` locks + `16/16` certificates), and APEX v4.5 Fortress (`6` lock entries + all certified reports).
3. **JSON & Schema Integrity:** Parses every `.json` artifact in `results/` and validates required summary fields.
4. **Hygiene & Zero-Leak Guard:** Verifies zero leaked API keys, private emails, or non-sealed local home paths across published reports and documentation.

---

## 2. Live Serverless Verification (`ALSI Certify Cloud`)

You can trigger live real-physics MuJoCo C + ONNX Runtime CPU rollouts and verify single-bit tamper detection directly against our public sandbox:

```bash
# 1. Health & catalog check (118 commercial embodiments, 15 live runnable)
curl -sS https://certify.alsilabs.com/health | python3 -m json.tool

# 2. Execute live 3-episode OOD verification for Unitree Go2
curl -sS -X POST https://certify.alsilabs.com/api/v1/demo/certify \
  -H "Content-Type: application/json" \
  -d '{"robot_id":"unitree-go2","episodes":3}' > /tmp/go2_cert.json

# 3. Cryptographically verify the unmodified certificate (expects verified: true)
curl -sS -X POST https://certify.alsilabs.com/api/v1/verify \
  -H "Content-Type: application/json" \
  -d @/tmp/go2_cert.json | python3 -m json.tool
```

Tampering with any single digit in `/tmp/go2_cert.json` and re-submitting to `/api/v1/verify` returns `"verified": false, "tamper_caught": true`.

---

## 3. In-Browser Web Crypto Verification

Visit [https://alsilabs.com/investors](https://alsilabs.com/investors) and click **Verify Audit Integrity Now** to compute the live SHA-256 digest of `alsilabs_sample_certificate_bundle.json` directly inside your browser using the native W3C Web Crypto API (`crypto.subtle.digest('SHA-256', ...)`).

---

## 4. Note on Sealed Legacy Artifacts

Files under `judge/` are byte-for-byte frozen under `judge/GAUNTLET_LOCK.sha256` from the original December 2026 Gauntlet v2 seal. They are intentionally never edited after sealing (even to adjust historical metadata paths) so that third-party SHA-256 checks against archived certificates always reproduce the exact original digests.

---

## 5. Statistical Methodology

All pass rates report exact **Wilson score 95% confidence intervals**, and head-to-head model or policy comparisons (such as Torture-DR gains and US vs. China VLA Arena comparisons) use **Newcombe-Wilson 95% confidence intervals** for difference of proportions at $\alpha = 0.05$. Full tables, ablations, and 64-character checksums are provided in [docs/ALSI_Labs_Technical_Report_v45_2026.pdf](docs/ALSI_Labs_Technical_Report_v45_2026.pdf).
