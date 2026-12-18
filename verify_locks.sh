#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== 1. Verifying judge/GAUNTLET_LOCK.sha256 (8/8 sealed files) ==="
(cd "$ROOT/judge" && LC_ALL=C sha256sum -c GAUNTLET_LOCK.sha256)

echo ""
echo "=== 2. Cross-checking certificate lock digests & visual strip SHA-256 ==="
python3 - "$ROOT" <<'PY'
import hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1])
lock_map = {}
for line in (root / "judge" / "GAUNTLET_LOCK.sha256").read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line:
        continue
    digest, fname = line.split(None, 1)
    lock_map[fname.strip()] = digest.strip()

certs = sorted((root / "results").glob("cert_*.json"))
if not certs:
    raise SystemExit("ERROR: No certificates found in results/")

checked_certs = 0
checked_strips = 0
for cp in certs:
    data = json.loads(cp.read_text(encoding="utf-8"))
    emb = data.get("gauntlet_lock_verified")
    if isinstance(emb, dict):
        for k, v in emb.items():
            if k in lock_map and lock_map[k] != v:
                raise SystemExit(f"MISMATCH in {cp.name} for {k}: {v} != {lock_map[k]}")
        checked_certs += 1
        print(f"  [OK] {cp.name}: status={data.get('final_status')} certified={data.get('certified')}")
    va = data.get("visual_audit") or {}
    strip_sha = va.get("strip_sha256")
    strip_path = va.get("strip_path") or ""
    if strip_sha and strip_path:
        bn = Path(strip_path).name
        local_img = root / "evidence" / bn
        if local_img.exists():
            got = hashlib.sha256(local_img.read_bytes()).hexdigest()
            if got != strip_sha:
                raise SystemExit(f"STRIP MISMATCH in {cp.name} ({bn}): {got} != {strip_sha}")
            checked_strips += 1
            print(f"       strip SHA-256 MATCH: evidence/{bn} ({got[:16]}...)")

print(f"\nALL CHECKS PASSED: 8/8 lock files, {checked_certs} detailed certificates, {checked_strips} visual strips.")
PY
