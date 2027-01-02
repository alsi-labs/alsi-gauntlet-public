#!/usr/bin/env python3
"""Sign ALSI Labs JSON evaluation certificates using the local out-of-repo Ed25519 private key.

Private key default: ~/.config/alsi-labs/keys/alsi_cert_ed25519.pem (chmod 600, NEVER committed).
Public key published at:
  - keys/alsi-signing-key.pub
  - https://alsilabs.com/.well-known/alsi-signing-key.pub
"""

from __future__ import annotations

import argparse
import base64
import datetime
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

from cryptography.hazmat.primitives import serialization

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from verify_cert import (  # noqa: E402
    SCOPE_DISCLAIMER,
    canonical_payload_sha256,
    compute_key_id,
    discover_certificate_files,
    signing_message,
    verify_certificate_dict,
)

DEFAULT_PRIVKEY = Path.home() / ".config" / "alsi-labs" / "keys" / "alsi_cert_ed25519.pem"
PUBLIC_KEY_URL = "https://alsilabs.com/.well-known/alsi-signing-key.pub"


def sign_certificate_dict(cert: Dict[str, Any], privkey_path: Path = DEFAULT_PRIVKEY) -> Dict[str, Any]:
    priv = serialization.load_pem_private_key(privkey_path.read_bytes(), password=None)
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    key_id = compute_key_id(pub_pem)
    payload_sha = canonical_payload_sha256(cert)
    sig_bytes = priv.sign(signing_message(payload_sha))
    out = {k: v for k, v in cert.items() if k != "signature"}
    out["signature"] = {
        "algorithm": "Ed25519",
        "key_id": key_id,
        "public_key_url": PUBLIC_KEY_URL,
        "canonical_payload_sha256": payload_sha,
        "signature_b64": base64.b64encode(sig_bytes).decode("ascii"),
        "signed_at_utc": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "scope_disclaimer": SCOPE_DISCLAIMER,
    }
    ok, rep = verify_certificate_dict(out, pub_pem)
    if not ok:
        raise RuntimeError(f"Self-verification failed after signing: {rep}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Sign ALSI Labs JSON certificate files with Ed25519.")
    parser.add_argument("files", nargs="*", help="JSON files to sign (defaults to all results/**/cert_*.json).")
    parser.add_argument("--privkey", default=os.environ.get("ALSI_ED25519_PRIVKEY", str(DEFAULT_PRIVKEY)))
    args = parser.parse_args()

    priv_path = Path(args.privkey).expanduser().resolve()
    if not priv_path.is_file():
        raise SystemExit(f"Private key not found: {priv_path}")

    targets = [Path(f).resolve() for f in args.files] if args.files else discover_certificate_files(REPO_ROOT)
    for fp in targets:
        data = json.loads(fp.read_text(encoding="utf-8"))
        signed = sign_certificate_dict(data, priv_path)
        fp.write_text(json.dumps(signed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[SIGNED] {fp.name} -> key_id={signed['signature']['key_id']} sha256={signed['signature']['canonical_payload_sha256'][:16]}...")
    print(f"Signed {len(targets)} certificate files cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
