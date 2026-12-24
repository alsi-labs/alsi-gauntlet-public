#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== 1. Verifying judge/GAUNTLET_LOCK.sha256 (8/8 sealed files) ==="
(cd "$ROOT/judge" && LC_ALL=C sha256sum -c GAUNTLET_LOCK.sha256)

echo ""
echo "=== 2. Cross-checking Gauntlet v2, Vanguard v3 & Multisector Hub certificates + visual strip SHA-256 ==="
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
    raise SystemExit("ERROR: No Gauntlet v2 certificates found in results/")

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

print("\n=== 3. Checking Vanguard v3 & ALSI Multisector Hub (8/8 pilots, 22 lock entries) ===")
v3_lock = root / "results" / "vanguard_v3" / "VANGUARD_LOCK.sha256"
v3_entries = [ln for ln in v3_lock.read_text(encoding="utf-8").splitlines() if ln.strip()]
assert len(v3_entries) == 5, f"Expected 5 Vanguard v3 lock entries, got {len(v3_entries)}"
v3_certs = sorted((root / "results" / "vanguard_v3").glob("cert_v3_*.json"))
assert len(v3_certs) == 3, f"Expected 3 Vanguard v3 certs, got {len(v3_certs)}"
print(f"  [OK] Vanguard v3: {len(v3_certs)}/3 certificates, {len(v3_entries)}/5 VANGUARD_LOCK entries")

ms_dir = root / "results" / "multisector"
ms_lock_files = [
    ("MULTISECTOR_LOCK.sha256", 9),
    ("MULTISECTOR_V2_CONTROLLERS_LOCK.sha256", 3),
    ("MULTISECTOR_LOTE2_LOCK.sha256", 8),
    ("MULTISECTOR_LOTE2_V2_CTRL_LOCK.sha256", 2),
]
ms_lock_total = 0
for lf, expected in ms_lock_files:
    p = ms_dir / lf
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != expected:
        raise SystemExit(f"LOCK COUNT MISMATCH in {lf}: {len(lines)} != {expected}")
    ms_lock_total += len(lines)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    print(f"  [OK] {lf}: {len(lines)} entries (file sha256={digest[:16]}...)")

ms_certs = sorted(ms_dir.glob("cert_m*.json"))
assert len(ms_certs) == 8, f"Expected 8 Multisector certs, got {len(ms_certs)}"
ms_strips_ok = 0
for cp in ms_certs:
    data = json.loads(cp.read_text(encoding="utf-8"))
    va = data.get("visual_qa") or {}
    strip_sha = va.get("strip_sha256")
    strip_path = va.get("strip_path") or ""
    if not strip_sha or not strip_path:
        raise SystemExit(f"MISSING visual_qa strip metadata in {cp.name}")
    bn = Path(strip_path).name
    local_img = root / "evidence" / "multisector" / bn
    if not local_img.exists():
        raise SystemExit(f"MISSING visual strip: evidence/multisector/{bn}")
    got = hashlib.sha256(local_img.read_bytes()).hexdigest()
    if got != strip_sha:
        raise SystemExit(f"MULTISECTOR STRIP MISMATCH in {cp.name} ({bn}): {got} != {strip_sha}")
    ms_strips_ok += 1
    print(f"  [OK] {cp.name}: status={data.get('status')} strip=evidence/multisector/{bn} ({got[:16]}...)")

lic_pub = ms_dir / "LICENSE_AUDIT_MULTISECTOR_PUBLIC.json"
lic_txt = lic_pub.read_text(encoding="utf-8")
if "workspace/" in lic_txt or "/Users/" in lic_txt:
    raise SystemExit("PRIVACY ERROR: local path leaked in LICENSE_AUDIT_MULTISECTOR_PUBLIC.json")
lic_data = json.loads(lic_txt)
print(f"  [OK] {lic_pub.name}: {lic_data['summary']['total_repos_audited']} repos audited, {lic_data['summary']['by_semaforo']['VERDE']} VERDE (0 local paths)")

print(
    f"\nALL CHECKS PASSED: 8/8 Gauntlet judge locks, {checked_certs} Gauntlet certs, {checked_strips} Gauntlet strips, "
    f"3/3 Vanguard v3 certs (5 lock entries), 8/8 Multisector Hub certs ({ms_lock_total} lock entries, {ms_strips_ok}/8 strips SHA-256 MATCH)."
)
PY
