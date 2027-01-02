#!/usr/bin/env python3
"""Verify SHA-256 integrity and Ed25519 signatures on ALSI Labs evaluation certificates.

Zero-dependency verification: uses `cryptography` when available and falls back
automatically to the standard `openssl pkeyutl -verify -rawin` CLI.

IMPORTANT SCOPE DISCLAIMER:
  SHA-256 digests and Ed25519 digital signatures prove byte-level integrity and
  ALSI Labs authorship of an evaluation record only. They do NOT certify
  physical hardware safety, functional electrical safety, or accredited
  third-party regulatory compliance.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_PUBKEY = REPO_ROOT / "keys" / "alsi-signing-key.pub"
DOMAIN_PREFIX = "ALSI-CERT-ED25519-V1:"
SCOPE_DISCLAIMER = (
    "Cryptographic SHA-256 hashes and Ed25519 signatures verify artifact integrity, "
    "provenance, and tamper-evidence of this evaluation record only; they do NOT "
    "certify physical hardware safety or constitute accredited third-party regulatory certification."
)


def canonical_payload_bytes(cert: Dict[str, Any]) -> bytes:
    """Serialize certificate excluding only the top-level `signature` envelope."""
    body = {k: v for k, v in cert.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def canonical_payload_sha256(cert: Dict[str, Any]) -> str:
    return hashlib.sha256(canonical_payload_bytes(cert)).hexdigest()


def signing_message(payload_sha256: str) -> bytes:
    return f"{DOMAIN_PREFIX}{payload_sha256}".encode("utf-8")


def compute_key_id(pubkey_pem: bytes) -> str:
    try:
        from cryptography.hazmat.primitives import serialization

        pub = serialization.load_pem_public_key(pubkey_pem)
        raw = pub.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
    except Exception:
        # Fallback: parse SPKI DER last 32 bytes (Ed25519 public key raw bytes)
        b64_lines = [
            ln.strip()
            for ln in pubkey_pem.decode("utf-8").splitlines()
            if ln.strip() and not ln.startswith("-----")
        ]
        der = base64.b64decode("".join(b64_lines))
        raw = der[-32:]
    return "alsi-ed25519-" + hashlib.sha256(raw).hexdigest()[:16]


def verify_ed25519_signature(pubkey_pem: bytes, message: bytes, signature_bytes: bytes) -> Tuple[bool, str]:
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.exceptions import InvalidSignature

        pub = serialization.load_pem_public_key(pubkey_pem)
        try:
            pub.verify(signature_bytes, message)
            return True, "cryptography"
        except InvalidSignature:
            return False, "cryptography:invalid_signature"
    except ImportError:
        pass

    # Zero-dependency fallback via OpenSSL 3.x CLI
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
        if res.returncode == 0:
            return True, "openssl"
        return False, f"openssl:{res.stderr.strip() or res.stdout.strip()}"


def verify_certificate_dict(cert: Dict[str, Any], pubkey_pem: bytes) -> Tuple[bool, Dict[str, Any]]:
    errors: List[str] = []
    sig = cert.get("signature")
    if not isinstance(sig, dict):
        return False, {"verified": False, "errors": ["Missing top-level 'signature' block"]}

    if sig.get("algorithm") != "Ed25519":
        errors.append(f"Unsupported signature algorithm: {sig.get('algorithm')}")

    expected_kid = compute_key_id(pubkey_pem)
    if sig.get("key_id") != expected_kid:
        errors.append(f"key_id mismatch: cert={sig.get('key_id')} expected={expected_kid}")

    recomputed_sha = canonical_payload_sha256(cert)
    claimed_sha = sig.get("canonical_payload_sha256")
    if claimed_sha != recomputed_sha:
        errors.append(f"SHA-256 tamper detected: claimed={claimed_sha} computed={recomputed_sha}")

    sig_b64 = sig.get("signature_b64", "")
    backend = "none"
    try:
        sig_bytes = base64.b64decode(sig_b64, validate=True)
    except Exception as exc:
        sig_bytes = b""
        errors.append(f"Invalid base64 signature: {exc}")

    if sig_bytes:
        ok, backend = verify_ed25519_signature(pubkey_pem, signing_message(recomputed_sha), sig_bytes)
        if not ok:
            errors.append(f"Ed25519 signature verification failed ({backend})")

    if not sig.get("signed_at_utc"):
        errors.append("Missing signed_at_utc timestamp")

    return len(errors) == 0, {
        "verified": len(errors) == 0,
        "algorithm": sig.get("algorithm"),
        "key_id": sig.get("key_id"),
        "canonical_payload_sha256": recomputed_sha,
        "signed_at_utc": sig.get("signed_at_utc"),
        "backend": backend,
        "errors": errors,
        "scope_disclaimer": SCOPE_DISCLAIMER,
    }


def verify_certificate_file(cert_path: Path, pubkey_path: Path = DEFAULT_PUBKEY) -> Tuple[bool, Dict[str, Any]]:
    pubkey_pem = pubkey_path.read_bytes()
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    ok, report = verify_certificate_dict(cert, pubkey_pem)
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
        description="Verify SHA-256 hash and Ed25519 digital signature of ALSI Labs evaluation certificates."
    )
    parser.add_argument("files", nargs="*", help="Certificate JSON file(s) to verify.")
    parser.add_argument("--all", action="store_true", help="Verify all results/**/cert_*.json certificates in the repository.")
    parser.add_argument("--pubkey", default=str(DEFAULT_PUBKEY), help="Path to Ed25519 public key PEM.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary.")
    args = parser.parse_args()

    pubkey_path = Path(args.pubkey).resolve()
    if not pubkey_path.is_file():
        print(f"ERROR: Public key not found at {pubkey_path}", file=sys.stderr)
        return 2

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
        ok, rep = verify_certificate_file(tp, pubkey_path)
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
            print(f"[{tag}] {rel} | key_id={r['key_id']} | sha256={r['canonical_payload_sha256'][:16]}... | backend={r['backend']}")
            for err in r["errors"]:
                print(f"       -> {err}")
        print(f"\nVerified {len(reports) - failures}/{len(reports)} certificates (Ed25519 + SHA-256).")
        print(f"Note: {SCOPE_DISCLAIMER}")

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
