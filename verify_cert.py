#!/usr/bin/env python3
"""Verify SHA-256 integrity, RFC 8785 (JCS) canonicalization, pinned Ed25519 signatures, and RFC 3161 timestamps.

Zero-dependency verification:
  - Uses RFC 8785 JSON Canonicalization Scheme (JCS) via `rfc8785_jcs.py` for v4.6.2+
    certificates (`"canonicalization": "RFC8785-JCS"`, domain prefix `ALSI-CERT-ED25519-JCS-V2:`),
    guaranteeing byte-identical digests across Python, Node.js/TS, and Go (`1.0 == 1`, `-0.0 == 0`,
    UTF-16 key order, compact UTF-8).
  - Preserves backward-compatible read/verify support for legacy v4.6.0/v4.6.1 certificates
    (`ALSI-CERT-ED25519-V1:`), emitting an explicit `LEGACY_SCHEMA_WARNING`.
  - Uses `cryptography` when available and falls back automatically to hardened OpenSSL 3.x CLI
    (`openssl pkeyutl -verify -rawin` requiring `"Signature Verified Successfully"`).
  - Supports RFC 3161 timestamp verification (`--verify-tsr <manifest> <manifest.tsr>`).

IMPORTANT SCOPE DISCLAIMER:
  SHA-256 digests, Ed25519 digital signatures, and RFC 3161 timestamps prove byte-level
  integrity, existence time, and ALSI Labs authorship of an evaluation record only.
  They do NOT certify physical hardware safety, functional electrical safety, or
  accredited third-party regulatory compliance.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
import tempfile
import unicodedata
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rfc8785_jcs import canonicalize as jcs_canonicalize  # noqa: E402

DEFAULT_PUBKEY = REPO_ROOT / "keys" / "alsi-signing-key.pub"
DEFAULT_PUBKEY_URL = "https://alsilabs.com/.well-known/alsi-signing-key.pub"
DEFAULT_FREETSA_CA = REPO_ROOT / "keys" / "freetsa_cacert.pem"
DEFAULT_FREETSA_TSA = REPO_ROOT / "keys" / "freetsa_tsa.crt"

# Pinned SHA-256 of ALSI Labs' official Ed25519 public key PEM (override ONLY with --allow-unpinned-key)
OFFICIAL_PUBKEY_PEM_SHA256 = "a71606d565aefc9c38a3ca0c4d2df6454950121f324afbd42a2b38b18358fafd"
OFFICIAL_KEY_ID = "alsi-ed25519-17ca6f57b5eb0123"

# RFC 8410 Ed25519 SubjectPublicKeyInfo ASN.1 DER prefix (12 bytes: OID 1.3.101.112) + 32-byte raw key = 44 bytes
ED25519_SPKI_DER_PREFIX = bytes.fromhex("302a300506032b6570032100")
ED25519_SPKI_DER_LEN = 44

CANONICALIZATION_JCS = "RFC8785-JCS"
CANONICALIZATION_LEGACY = "LEGACY-PYTHON-NFC-V1"

DOMAIN_PREFIX_JCS_V2 = "ALSI-CERT-ED25519-JCS-V2:"
DOMAIN_PREFIX_LEGACY_V1 = "ALSI-CERT-ED25519-V1:"
DOMAIN_PREFIX = DOMAIN_PREFIX_JCS_V2

# Notice: `canonicalization` and `certificate_schema` remain INSIDE the signed payload to prevent downgrade attacks.
LIVE_ENVELOPE_FIELDS = frozenset(
    {
        "canonical_payload_sha256",
        "signature_algorithm",
        "signature_key_id",
        "signature_b64",
        "public_key_url",
        "signed_at_utc",
        "canonicalization_spec",
        "signed_message_format",
    }
)
SCOPE_DISCLAIMER = (
    "Cryptographic SHA-256 hashes and Ed25519 signatures verify artifact integrity, "
    "provenance, and tamper-evidence of this evaluation record only; they do NOT "
    "certify physical hardware safety or constitute accredited third-party regulatory certification."
)
LEGACY_SCHEMA_WARNING = (
    "LEGACY_SCHEMA_WARNING: Certificate uses pre-RFC8785 legacy canonicalization "
    "(ALSI-CERT-ED25519-V1). Re-sign with RFC8785-JCS (schema v4.6.2) for cross-language verification."
)


def _nfc_normalize(obj: Any) -> Any:
    """Legacy v4.6.0/v4.6.1 recursive Unicode NFC normalization (kept solely for backward compatibility)."""
    if isinstance(obj, str):
        return unicodedata.normalize("NFC", obj)
    if isinstance(obj, dict):
        return {_nfc_normalize(k): _nfc_normalize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_nfc_normalize(v) for v in obj]
    if isinstance(obj, tuple):
        return [_nfc_normalize(v) for v in obj]
    return obj


def _unwrap_live_response(cert: Dict[str, Any]) -> Dict[str, Any]:
    """Accept either a bare certificate dict or a full live Certify Cloud DemoCertifyResponse JSON."""
    if (
        isinstance(cert.get("certificate"), dict)
        and "signature" not in cert
        and "canonical_payload_sha256" not in cert
    ):
        return cert["certificate"]
    return cert


def _is_live_flat_cert(cert: Dict[str, Any]) -> bool:
    return "signature" not in cert and (
        "signature_algorithm" in cert or "canonical_payload_sha256" in cert
    )


def _extract_unsigned_body(cert: Dict[str, Any]) -> Dict[str, Any]:
    unwrapped = _unwrap_live_response(cert)
    if _is_live_flat_cert(unwrapped):
        return {k: v for k, v in unwrapped.items() if k not in LIVE_ENVELOPE_FIELDS}
    return {k: v for k, v in unwrapped.items() if k != "signature"}


def detect_canonicalization(cert: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """Detect canonicalization scheme (`RFC8785-JCS` vs legacy pre-JCS v1).

    Returns `(canonicalization_mode, error_or_none)`.
    """
    unwrapped = _unwrap_live_response(cert)
    is_live = _is_live_flat_cert(unwrapped)
    top_canon = unwrapped.get("canonicalization")

    if is_live:
        if top_canon is None:
            return CANONICALIZATION_LEGACY, None
        if top_canon == CANONICALIZATION_JCS:
            return CANONICALIZATION_JCS, None
        return str(top_canon), f"Unsupported canonicalization: {top_canon}"

    sig = unwrapped.get("signature")
    sig_canon = sig.get("canonicalization") if isinstance(sig, dict) else None
    if top_canon is not None and sig_canon is not None and top_canon != sig_canon:
        return str(sig_canon), f"Canonicalization mismatch between payload ({top_canon}) and signature ({sig_canon})"
    chosen = sig_canon if sig_canon is not None else top_canon
    if chosen is None:
        return CANONICALIZATION_LEGACY, None
    if chosen == CANONICALIZATION_JCS:
        return CANONICALIZATION_JCS, None
    return str(chosen), f"Unsupported canonicalization: {chosen}"


def canonical_payload_bytes(cert: Dict[str, Any], *, mode: Optional[str] = None) -> bytes:
    """Serialize unsigned certificate payload deterministically using RFC 8785 (JCS) or legacy v1."""
    if mode is None:
        detected, err = detect_canonicalization(cert)
        if err:
            raise ValueError(err)
        # Default to RFC8785-JCS for unsigned payloads that don't yet carry signature fields
        unwrapped = _unwrap_live_response(cert)
        has_sig = ("signature" in unwrapped) or ("signature_b64" in unwrapped) or ("canonical_payload_sha256" in unwrapped)
        mode = detected if has_sig else (
            CANONICALIZATION_JCS if unwrapped.get("canonicalization") in (None, CANONICALIZATION_JCS) else detected
        )

    body = _extract_unsigned_body(cert)
    if mode == CANONICALIZATION_JCS:
        return jcs_canonicalize(body)
    if mode == CANONICALIZATION_LEGACY:
        normalized = _nfc_normalize(body)
        return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    raise ValueError(f"Unsupported canonicalization mode: {mode}")


def canonical_payload_sha256(cert: Dict[str, Any], *, mode: Optional[str] = None) -> str:
    return hashlib.sha256(canonical_payload_bytes(cert, mode=mode)).hexdigest()


def signing_message(payload_sha256: str, *, mode: str = CANONICALIZATION_JCS) -> bytes:
    prefix = DOMAIN_PREFIX_JCS_V2 if mode == CANONICALIZATION_JCS else DOMAIN_PREFIX_LEGACY_V1
    return f"{prefix}{payload_sha256}".encode("utf-8")


def extract_ed25519_raw_pubkey(pubkey_pem: bytes) -> bytes:
    """Strictly parse Ed25519 SPKI PEM, validating exact 44-byte DER length and RFC 8410 OID 1.3.101.112."""
    text = pubkey_pem.decode("utf-8")
    b64_lines = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip() and not ln.startswith("-----")
    ]
    if not b64_lines:
        raise ValueError("Empty PEM public key.")
    der = base64.b64decode("".join(b64_lines), validate=True)
    if len(der) != ED25519_SPKI_DER_LEN or not der.startswith(ED25519_SPKI_DER_PREFIX):
        raise ValueError(
            f"Invalid Ed25519 SPKI key: expected {ED25519_SPKI_DER_LEN}-byte DER with RFC 8410 OID 1.3.101.112 prefix, got {len(der)} bytes."
        )
    return der[len(ED25519_SPKI_DER_PREFIX) :]


def compute_key_id(pubkey_pem: bytes) -> str:
    raw = extract_ed25519_raw_pubkey(pubkey_pem)
    return "alsi-ed25519-" + hashlib.sha256(raw).hexdigest()[:16]


def check_pubkey_pin(pubkey_pem: bytes, allow_unpinned: bool = False) -> Tuple[bool, str]:
    """Verify the Ed25519 public key matches ALSI Labs' pinned SHA-256 digest unless explicitly bypassed."""
    canonical_pem = pubkey_pem.strip() + b"\n"
    got_sha = hashlib.sha256(canonical_pem).hexdigest()
    if got_sha == OFFICIAL_PUBKEY_PEM_SHA256:
        return True, got_sha
    if allow_unpinned:
        return True, f"UNPINNED:{got_sha}"
    return (
        False,
        f"Public key SHA-256 pin mismatch: got={got_sha} expected={OFFICIAL_PUBKEY_PEM_SHA256} "
        "(pass --allow-unpinned-key only for non-official test keys)",
    )


def fetch_pubkey_from_url(url: str = DEFAULT_PUBKEY_URL, timeout: float = 15.0) -> bytes:
    if not url.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS public key URL: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "alsi-verify-cert/4.6.2"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} fetching public key from {url}")
        return resp.read()


def verify_ed25519_signature(
    pubkey_pem: bytes,
    message: bytes,
    signature_bytes: bytes,
    force_openssl: bool = False,
) -> Tuple[bool, str]:
    """Verify Ed25519 signature via cryptography or hardened OpenSSL 3.x fallback."""
    extract_ed25519_raw_pubkey(pubkey_pem)
    if len(signature_bytes) != 64:
        return False, f"invalid_signature_length:{len(signature_bytes)}"

    if not force_openssl:
        try:
            from cryptography.exceptions import InvalidSignature
            from cryptography.hazmat.primitives import serialization
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

            pub = serialization.load_pem_public_key(pubkey_pem)
            if not isinstance(pub, Ed25519PublicKey):
                return False, "cryptography:not_ed25519_key"
            try:
                pub.verify(signature_bytes, message)
                return True, "cryptography"
            except InvalidSignature:
                return False, "cryptography:invalid_signature"
        except ImportError:
            pass

    # Hardened zero-dependency fallback via OpenSSL 3.x CLI
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        pub_f = td_p / "pub.pem"
        msg_f = td_p / "msg.bin"
        sig_f = td_p / "sig.bin"
        pub_f.write_bytes(pubkey_pem)
        msg_f.write_bytes(message)
        sig_f.write_bytes(signature_bytes)
        res = subprocess.run(
            [
                "openssl",
                "pkeyutl",
                "-verify",
                "-pubin",
                "-inkey",
                str(pub_f),
                "-rawin",
                "-in",
                str(msg_f),
                "-sigfile",
                str(sig_f),
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and "Signature Verified Successfully" in res.stdout:
            return True, "openssl"
        return False, f"openssl:{(res.stderr or res.stdout).strip() or 'verification_failed'}"


def verify_rfc3161_tsr(
    data_path: Path,
    tsr_path: Path,
    ca_file: Path = DEFAULT_FREETSA_CA,
    untrusted_file: Optional[Path] = DEFAULT_FREETSA_TSA,
) -> Tuple[bool, Dict[str, Any]]:
    """Verify an RFC 3161 timestamp response (.tsr) against a data file using OpenSSL `ts -verify`."""
    if not data_path.is_file():
        return False, {"verified": False, "error": f"Data file not found: {data_path}"}
    if not tsr_path.is_file():
        return False, {"verified": False, "error": f"TSR file not found: {tsr_path}"}
    if not ca_file.is_file():
        return False, {"verified": False, "error": f"TSA CA certificate not found: {ca_file}"}

    cmd = [
        "openssl",
        "ts",
        "-verify",
        "-data",
        str(data_path),
        "-in",
        str(tsr_path),
        "-CAfile",
        str(ca_file),
    ]
    if untrusted_file is not None and untrusted_file.is_file():
        cmd.extend(["-untrusted", str(untrusted_file)])

    res = subprocess.run(cmd, capture_output=True, text=True)
    ok = res.returncode == 0 and "Verification: OK" in res.stdout

    reply_res = subprocess.run(
        ["openssl", "ts", "-reply", "-in", str(tsr_path), "-text"],
        capture_output=True,
        text=True,
    )
    time_line = ""
    for ln in reply_res.stdout.splitlines():
        if "Time stamp:" in ln:
            time_line = ln.strip()
            break

    return ok, {
        "verified": ok,
        "data_file": str(data_path),
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "tsr_file": str(tsr_path),
        "timestamp": time_line or None,
        "stdout": res.stdout.strip(),
        "stderr": res.stderr.strip(),
    }


def verify_certificate_dict(
    cert: Dict[str, Any],
    pubkey_pem: bytes,
    allow_unpinned: bool = False,
    force_openssl: bool = False,
) -> Tuple[bool, Dict[str, Any]]:
    errors: List[str] = []
    warnings: List[str] = []

    pin_ok, pin_info = check_pubkey_pin(pubkey_pem, allow_unpinned=allow_unpinned)
    if not pin_ok:
        errors.append(pin_info)

    try:
        expected_kid = compute_key_id(pubkey_pem)
    except Exception as exc:
        return False, {"verified": False, "errors": [f"Invalid Ed25519 public key: {exc}"], "warnings": []}

    unwrapped = _unwrap_live_response(cert)
    is_live = _is_live_flat_cert(unwrapped)
    canon_mode, canon_err = detect_canonicalization(unwrapped)
    if canon_err:
        errors.append(canon_err)

    is_legacy = canon_mode == CANONICALIZATION_LEGACY
    if is_legacy:
        warnings.append(LEGACY_SCHEMA_WARNING)

    if is_live:
        alg = unwrapped.get("signature_algorithm")
        kid = unwrapped.get("signature_key_id")
        claimed_sha = unwrapped.get("canonical_payload_sha256")
        sig_b64 = unwrapped.get("signature_b64", "")
        signed_at = unwrapped.get("signed_at_utc") or unwrapped.get("issued_at_utc")
        cert_schema = unwrapped.get("certificate_schema") or ("4.6.2" if not is_legacy else "4.6.1")
        cert_format = f"live_certify_cloud_v{cert_schema}"
    else:
        sig = unwrapped.get("signature")
        if not isinstance(sig, dict):
            return False, {
                "verified": False,
                "errors": ["Missing top-level 'signature' block (or live Ed25519 fields)"],
                "warnings": warnings,
            }
        alg = sig.get("algorithm")
        kid = sig.get("key_id")
        claimed_sha = sig.get("canonical_payload_sha256")
        sig_b64 = sig.get("signature_b64", "")
        signed_at = sig.get("signed_at_utc")
        cert_format = "repo_nested_ed25519_jcs_v2" if not is_legacy else "repo_nested_ed25519_legacy_v1"

    if alg != "Ed25519":
        errors.append(f"Unsupported signature algorithm: {alg}")

    if kid != expected_kid:
        errors.append(f"key_id mismatch: cert={kid} expected={expected_kid}")

    recomputed_sha = ""
    if not canon_err:
        try:
            recomputed_sha = canonical_payload_sha256(unwrapped, mode=canon_mode)
            if claimed_sha != recomputed_sha:
                errors.append(f"SHA-256 tamper detected: claimed={claimed_sha} computed={recomputed_sha}")
        except Exception as exc:
            errors.append(f"Canonicalization error ({canon_mode}): {exc}")

    backend = "none"
    try:
        sig_bytes = base64.b64decode(str(sig_b64), validate=True)
    except Exception as exc:
        sig_bytes = b""
        errors.append(f"Invalid base64 signature: {exc}")

    if sig_bytes and recomputed_sha:
        ok, backend = verify_ed25519_signature(
            pubkey_pem,
            signing_message(recomputed_sha, mode=canon_mode),
            sig_bytes,
            force_openssl=force_openssl,
        )
        if not ok:
            errors.append(f"Ed25519 signature verification failed ({backend})")

    if not signed_at:
        errors.append("Missing signed_at_utc timestamp")

    return len(errors) == 0, {
        "verified": len(errors) == 0,
        "format": cert_format,
        "canonicalization": canon_mode,
        "legacy_schema": is_legacy,
        "algorithm": alg,
        "key_id": kid,
        "pubkey_pin": pin_info,
        "canonical_payload_sha256": recomputed_sha,
        "signed_at_utc": signed_at,
        "backend": backend,
        "warnings": warnings,
        "errors": errors,
        "scope_disclaimer": SCOPE_DISCLAIMER,
    }


def verify_certificate_file(
    cert_path: Path,
    pubkey_pem: bytes,
    allow_unpinned: bool = False,
    force_openssl: bool = False,
) -> Tuple[bool, Dict[str, Any]]:
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    ok, report = verify_certificate_dict(
        cert,
        pubkey_pem,
        allow_unpinned=allow_unpinned,
        force_openssl=force_openssl,
    )
    report["file"] = str(cert_path)
    return ok, report


def discover_certificate_files(root: Path) -> List[Path]:
    found: List[Path] = []
    for p in sorted((root / "results").rglob("cert_*.json")):
        if p.is_file():
            found.append(p)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify SHA-256 hash, RFC 8785 (JCS), pinned Ed25519 signature, and RFC 3161 timestamps of ALSI Labs records."
    )
    parser.add_argument("files", nargs="*", help="Certificate JSON file(s) to verify (repo or live Certify Cloud output).")
    parser.add_argument("--all", action="store_true", help="Verify all results/**/cert_*.json certificates in the repository.")
    parser.add_argument("--pubkey", default=str(DEFAULT_PUBKEY), help="Path to Ed25519 public key PEM.")
    parser.add_argument("--pubkey-url", default="", help="HTTPS URL to fetch Ed25519 public key (still SHA-256 pinned by default).")
    parser.add_argument("--allow-unpinned-key", action="store_true", help="Explicitly allow a non-pinned public key (testing only).")
    parser.add_argument("--force-openssl", action="store_true", help="Force OpenSSL CLI verification backend.")
    parser.add_argument("--verify-tsr", nargs=2, metavar=("DATA_FILE", "TSR_FILE"), help="Verify an RFC 3161 .tsr timestamp against DATA_FILE.")
    parser.add_argument("--ca-file", default=str(DEFAULT_FREETSA_CA), help="CA bundle PEM for --verify-tsr.")
    parser.add_argument("--tsa-cert", default=str(DEFAULT_FREETSA_TSA), help="Untrusted TSA leaf certificate for --verify-tsr.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary.")
    args = parser.parse_args()

    if args.verify_tsr:
        ok, rep = verify_rfc3161_tsr(
            Path(args.verify_tsr[0]).resolve(),
            Path(args.verify_tsr[1]).resolve(),
            ca_file=Path(args.ca_file).resolve(),
            untrusted_file=Path(args.tsa_cert).resolve() if args.tsa_cert else None,
        )
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            tag = "OK" if ok else "FAIL"
            print(f"[TSR {tag}] data={rep.get('data_file')} | {rep.get('timestamp') or rep.get('stderr')}")
        return 0 if ok else 1

    if args.pubkey_url:
        try:
            pubkey_pem = fetch_pubkey_from_url(args.pubkey_url)
        except Exception as exc:
            print(f"ERROR: Failed fetching public key from {args.pubkey_url}: {exc}", file=sys.stderr)
            return 2
    else:
        pubkey_path = Path(args.pubkey).resolve()
        if not pubkey_path.is_file():
            print(f"ERROR: Public key not found at {pubkey_path}", file=sys.stderr)
            return 2
        pubkey_pem = pubkey_path.read_bytes()

    pin_ok, pin_msg = check_pubkey_pin(pubkey_pem, allow_unpinned=args.allow_unpinned_key)
    if not pin_ok:
        print(f"ERROR: {pin_msg}", file=sys.stderr)
        return 2
    if args.allow_unpinned_key and pin_msg.startswith("UNPINNED:"):
        print(f"WARNING: Verifying with UNPINNED Ed25519 key ({pin_msg})", file=sys.stderr)

    targets: List[Path] = []
    if args.all or not args.files:
        targets = discover_certificate_files(REPO_ROOT)
    else:
        targets = [Path(f).resolve() for f in args.files]

    if not targets:
        print("ERROR: No certificate files found.", file=sys.stderr)
        return 2

    reports = []
    failures = 0
    for tp in targets:
        ok, rep = verify_certificate_file(
            tp,
            pubkey_pem,
            allow_unpinned=args.allow_unpinned_key,
            force_openssl=args.force_openssl,
        )
        reports.append(rep)
        if not ok:
            failures += 1

    if args.json:
        print(json.dumps({"total": len(reports), "passed": len(reports) - failures, "failed": failures, "reports": reports}, indent=2))
    else:
        for r in reports:
            rel = r["file"]
            try:
                rel = str(Path(rel).relative_to(REPO_ROOT))
            except Exception:
                pass
            tag = "OK" if r["verified"] else "FAIL"
            sha_disp = (r.get("canonical_payload_sha256") or "")[:16]
            canon = r.get("canonicalization")
            print(f"[{tag}] {rel} | canon={canon} | key_id={r.get('key_id')} | sha256={sha_disp}... | backend={r.get('backend')}")
            for warn in r.get("warnings", []):
                print(f"       WARNING: {warn}", file=sys.stderr)
            for err in r.get("errors", []):
                print(f"       -> {err}")
        print(f"\nVerified {len(reports) - failures}/{len(reports)} certificates (Ed25519 + SHA-256).")
        print(f"Note: {SCOPE_DISCLAIMER}")

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
