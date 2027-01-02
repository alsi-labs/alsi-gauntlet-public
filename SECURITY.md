# Security & Cryptographic Integrity Policy

## 1. Responsible Disclosure

If you discover a security issue, cryptographic verification flaw, data leak, or evaluation exploit in `alsi-gauntlet-public`, `alsilabs.com`, or `certify.alsilabs.com`, please report it privately to:

- **Email:** `javier@alsilabs.com`
- **Target initial response:** within 48 hours

---

## 2. Cryptographic Signing & Key Management (`v4.6.0`)

- **Signing Algorithm:** `Ed25519` over canonical RFC 8785-style sorted JSON + `SHA-256` payload digest.
- **Key ID:** `alsi-ed25519-17ca6f57b5eb0123`
- **Public Key Locations:**
  - `https://alsilabs.com/.well-known/alsi-signing-key.pub`
  - `keys/alsi-signing-key.pub`
- **Private Key Isolation:** Stored strictly offline outside all Git repositories, cloud images, and public buckets (`chmod 600`).
- **External Timestamp Anchor:** Signed release manifest (`keys/RELEASE_MANIFEST_v4.6.0.sha256` + `.sig`) anchored via annotated Git tag `v4.6.0` and RFC 3161 TSA token (`keys/RELEASE_MANIFEST_v4.6.0.sha256.tsr`).

---

## 3. Explicit Security & Safety Scope Disclaimer

**Cryptographic integrity is not physical safety.** A valid SHA-256 hash and Ed25519 signature prove only that a specific evaluation record was produced by ALSI Labs LLC and has not been altered since signing. They do **not** guarantee physical robot safety, functional safety compliance (`ISO 13849 PL d`, `IEC 61508 SIL 2`), or third-party NRTL certification (`UL 3115`).

---

## 4. Public Repository Privacy Guarantees

Automated tests (`tests/test_release_integrity.py`) run in CI on every push to enforce:
- Zero personal email addresses (checked via SHA-256 digests and personal-domain rules, never stored in plaintext in code).
- Zero local workstation home-directory paths.
- Zero API keys, cloud credentials, or private keys.
- Zero internal automation handles.
