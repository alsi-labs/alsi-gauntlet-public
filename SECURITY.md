# Security, Integrity & Commercial IP Policy

## 1. Reporting Security or Verification Integrity Issues

If you discover a potential cryptographic discrepancy, physics-gate bypass, secret leak, or vulnerability in `alsi-gauntlet-public`, `https://alsilabs.com`, or `https://certify.alsilabs.com`, please report it responsibly via email:

- **Security & Integrity Contact:** `javier@alsilabs.com`
- **Organization:** ALSI Labs LLC (Columbus, Ohio, USA · Ohio Charter #5725287)
- **Response Target:** Initial acknowledgement within 48 hours.

Please do not run automated denial-of-service loads against `https://certify.alsilabs.com` (per-IP `429` rate limits and `413` payload caps are enforced to preserve free public sandbox availability).

---

## 2. Commercial IP Governance (100% GREEN Open Licenses)

ALSI Labs enforces a strict permissive-license boundary across all commercial benchmarks, adapters, and published policies:
- **Permitted upstream licenses:** `MIT`, `Apache-2.0`, `BSD-3-Clause` (plus `MPL-2.0` / `CC-BY-4.0` where applicable for documentation/data).
- **Explicitly excluded from commercial code & weights:** `GPL-3.0`, `AGPL`, `LGPL`, and `CC-BY-NC` / non-commercial weights.

See `results/multisector/LICENSE_AUDIT_MULTISECTOR_PUBLIC.json` for the audited 79-repository commercial license ledger.

---

## 3. Zero-Secret & Zero-PII Public Repository Guarantee

- No API keys, cloud credentials, private keys, or personal contact data are stored in this repository.
- Automated CI (`.github/workflows/verify-locks.yml`) and `tests/test_release_integrity.py` scan published artifacts on every commit to prevent accidental credential or private path leakage.
