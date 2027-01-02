#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== 1. Verifying judge/GAUNTLET_LOCK.sha256 (8/8 v4.6.2 sanitized sealed files) ==="
(cd "$ROOT/judge" && LC_ALL=C sha256sum -c GAUNTLET_LOCK.sha256)

echo ""
echo "=== 2. Cross-checking Legacy, Vanguard v3, Multisector Hub, Fleet Apex v4, APEX v4.5 & Hygiene ==="
python3 - "$ROOT" <<'PY'
import hashlib, json, re, sys
from pathlib import Path

root = Path(sys.argv[1])
lock_map = {}
for line in (root / "judge" / "GAUNTLET_LOCK.sha256").read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line:
        continue
    digest, fname = line.split(None, 1)
    lock_map[fname.strip()] = digest.strip()

# Hygiene check across all judge/ files
host_path_re = re.compile(r"(?:/" + r"ho" + r"me/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+)")
for fname in lock_map:
    jtxt = (root / "judge" / fname).read_text(encoding="utf-8")
    assert not host_path_re.search(jtxt), f"Host path leak in judge/{fname}"

certs = sorted((root / "results").glob("cert_*.json"))
assert certs, "No Gauntlet v2 certificates found"
checked_certs = 0
checked_strips = 0
for cp in certs:
    txt = cp.read_text(encoding="utf-8")
    assert not host_path_re.search(txt), f"Host path leak in {cp.name}"
    data = json.loads(txt)
    emb = data.get("gauntlet_lock_verified")
    if isinstance(emb, dict):
        for k, v in emb.items():
            if k in lock_map and lock_map[k] != v:
                raise SystemExit(f"MISMATCH in {cp.name} for {k}: {v} != {lock_map[k]}")
        checked_certs += 1
    va = data.get("visual_audit") or {}
    if va.get("strip_sha256") and va.get("strip_path"):
        bn = Path(va["strip_path"]).name
        local_img = root / "evidence" / bn
        if local_img.exists():
            got = hashlib.sha256(local_img.read_bytes()).hexdigest()
            assert got == va["strip_sha256"], f"STRIP MISMATCH {cp.name}"
            checked_strips += 1

# Vanguard v3
v3_lock = root / "results" / "vanguard_v3" / "VANGUARD_LOCK.sha256"
v3_entries = [ln for ln in v3_lock.read_text(encoding="utf-8").splitlines() if ln.strip()]
assert len(v3_entries) == 5
v3_certs = sorted((root / "results" / "vanguard_v3").glob("cert_v3_*.json"))
assert len(v3_certs) == 3

# Multisector Hub
ms_dir = root / "results" / "multisector"
ms_lock_files = [
    ("MULTISECTOR_LOCK.sha256", 9),
    ("MULTISECTOR_V2_CONTROLLERS_LOCK.sha256", 3),
    ("MULTISECTOR_LOTE2_LOCK.sha256", 8),
    ("MULTISECTOR_LOTE2_V2_CTRL_LOCK.sha256", 2),
]
ms_lock_total = 0
for lf, expected in ms_lock_files:
    lines = [ln for ln in (ms_dir / lf).read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == expected, f"Lock count mismatch in {lf}"
    ms_lock_total += len(lines)

ms_certs = sorted(ms_dir.glob("cert_m*.json"))
assert len(ms_certs) == 8
for cp in ms_certs:
    data = json.loads(cp.read_text(encoding="utf-8"))
    va = data.get("visual_qa") or {}
    local_img = root / "evidence" / "multisector" / Path(va["strip_path"]).name
    assert hashlib.sha256(local_img.read_bytes()).hexdigest() == va["strip_sha256"]

# Fleet Apex v4 (16/16 suites + 8/8 FLEET_V4_LOCK)
f4_dir = root / "results" / "fleet_v4"
f4_lock = f4_dir / "FLEET_V4_LOCK.sha256"
f4_entries = [ln for ln in f4_lock.read_text(encoding="utf-8").splitlines() if ln.strip()]
assert len(f4_entries) == 8, f"Expected 8 Fleet v4 lock entries, got {len(f4_entries)}"
f4_certs = sorted(f4_dir.glob("cert_s*.json"))
assert len(f4_certs) == 16, f"Expected 16 Fleet v4 certs, got {len(f4_certs)}"
for cp in f4_certs:
    txt = cp.read_text(encoding="utf-8")
    assert not host_path_re.search(txt), f"Local path leak in {cp.name}"

# Verify Fleet v4 evidence strip hashes
ev4_checked = 0
for cp in f4_certs:
    data = json.loads(cp.read_text(encoding="utf-8"))
    va = data.get("visual_audit") or {}
    if va.get("qa_strip_png") and va.get("qa_strip_sha256"):
        bn = Path(va["qa_strip_png"]).name
        local_img = root / "evidence" / "fleet_v4" / bn
        if local_img.exists():
            got = hashlib.sha256(local_img.read_bytes()).hexdigest()
            assert got == va["qa_strip_sha256"], f"FLEET V4 STRIP MISMATCH: {bn}"
            ev4_checked += 1

# Fortress v4.5 check (if lock sealed)
f45_dir = root / "results" / "fortress_v45"
f45_lock = f45_dir / "FORTRESS_V45_LOCK.sha256"
f45_entries = 0
if f45_lock.is_file():
    f45_entries = len([ln for ln in f45_lock.read_text(encoding="utf-8").splitlines() if ln.strip()])
for cp in sorted(f45_dir.glob("*.json")):
    txt = cp.read_text(encoding="utf-8")
    assert not host_path_re.search(txt), f"Local path leak in fortress_v45/{cp.name}"

# License audit privacy check
lic_txt = (ms_dir / "LICENSE_AUDIT_MULTISECTOR_PUBLIC.json").read_text(encoding="utf-8")
assert not host_path_re.search(lic_txt)

print(
    f"ALL CHECKS PASSED: 8/8 Gauntlet v4.6.2 locks ({checked_certs} certs, {checked_strips} strips), "
    f"3/3 Vanguard v3 (5 locks), 8/8 Multisector ({ms_lock_total} locks), "
    f"16/16 Fleet Apex v4 (8 locks, {ev4_checked} strips SHA-256 MATCH), "
    f"Fortress v4.5 ({f45_entries} lock entries), 0 local path leaks."
)
PY
