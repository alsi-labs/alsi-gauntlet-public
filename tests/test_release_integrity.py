"""Zero-dependency cryptographic, schema, and hygiene integrity tests for alsi-gauntlet-public (v4.6.2)."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_SECRET_PATTERNS = [
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY"),
]

# SHA-256 digests of blocked personal email addresses (never stored in plaintext)
BLOCKED_EMAIL_SHA256S = {
    "88c1d9f1325b95b037b4ee830365e686068b2b267cd40292f3376f89fb98293c",
    "a9c6345f3c5d29c144486108a8d6fa69dc5c38ad965f5e75d7e6c2fb067267fa",
}

BLOCKED_PERSONAL_EMAIL_DOMAINS = {
    "gmail.com",
    "proton.me",
    "protonmail.com",
    "yahoo.com",
    "hotmail.com",
    "outlook.com",
}

# SHA-256 digests of blocked internal workflow handles (never stored in plaintext)
BLOCKED_HANDLE_SHA256S = {
    "77a9db0eb5339860ac32ca14ff1d244b6b01e382ab36add6c8da242dd04102df",
    "8604567df786e2d50ba001df2e0c51d3837b288e94b2d8dea9b749c44982aa0a",
    "6fa56bc0109d5e3f9f6a44350b37313ca468d791bb8cb25b9eb61400541212dc",
    "5e950b284f74e17915d0ed782477212aa720e1d36059a0f8caba52cb1919acbf",
    "3f27dd24544bebd82bc0b9fcde9de637edf86976cfeaf84312985438381eb5f2",
}

EMAIL_EXTRACT_RE = re.compile(r"\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\\?\.[A-Za-z]{2,})\b")
HOST_HOME_PATH_RE = re.compile(r"(?:/" + r"ho" + r"me/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+)")
HANDLE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9._%+-])@([a-z][a-z0-9_-]{3,40})\b|\b([a-z]+-[a-z]+-[a-z0-9-]+)\b", re.IGNORECASE)
WORKER_PREFIX_RE = re.compile(r"\b" + "ab" + r"eja-[a-z0-9_-]+\b", re.IGNORECASE)


class TestPublicReleaseIntegrity(unittest.TestCase):
    def test_verify_locks_script_passes(self) -> None:
        res = subprocess.run(
            ["bash", str(REPO_ROOT / "verify_locks.sh")],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)
        self.assertIn("ALL CHECKS PASSED", res.stdout)

    def test_ed25519_verify_cert_passes_and_rejects_tamper(self) -> None:
        res = subprocess.run(
            ["python3", str(REPO_ROOT / "verify_cert.py"), "--all", "--json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)
        summary = json.loads(res.stdout)
        self.assertGreaterEqual(summary["total"], 40)
        self.assertEqual(summary["failed"], 0)

        import copy
        import sys
        import unicodedata

        sys.path.insert(0, str(REPO_ROOT))
        from verify_cert import (
            canonical_payload_bytes,
            compute_key_id,
            verify_certificate_dict,
            verify_rfc3161_tsr,
        )

        pub = (REPO_ROOT / "keys" / "alsi-signing-key.pub").read_bytes()
        sample = json.loads((REPO_ROOT / "results" / "fleet_v4" / "cert_s02_g1_loco_apex.json").read_text(encoding="utf-8"))
        ok_ossl, rep_ossl = verify_certificate_dict(sample, pub, force_openssl=True)
        self.assertTrue(ok_ossl, msg=str(rep_ossl))
        self.assertEqual(rep_ossl["backend"], "openssl")

        # Negative test: 1-field mutation MUST fail verification
        tampered = copy.deepcopy(sample)
        tampered["ood_evaluation"]["passed"] = 999
        ok, rep = verify_certificate_dict(tampered, pub)
        self.assertFalse(ok)
        self.assertTrue(any("tamper" in e.lower() for e in rep["errors"]))

        # Negative test: SPKI DER OID / length validation must reject forged PEM
        with self.assertRaises(ValueError):
            compute_key_id(b"-----BEGIN PUBLIC KEY-----\nAAAA\n-----END PUBLIC KEY-----\n")

        # RFC 8785 (JCS) numeric invariance: 1.0 == 1, -0.0 == 0, key order invariant
        jcs_a = {"b": 1.0, "a": -0.0, "canonicalization": "RFC8785-JCS"}
        jcs_b = {"canonicalization": "RFC8785-JCS", "a": 0, "b": 1}
        self.assertEqual(canonical_payload_bytes(jcs_a), canonical_payload_bytes(jcs_b))

        # Test public key pin rejection + explicit allow_unpinned + live Certify Cloud v4.6.2 (RFC8785-JCS) format
        try:
            import base64
            from cryptography.hazmat.primitives import serialization
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
            from verify_cert import CANONICALIZATION_JCS, canonical_payload_sha256, signing_message

            ephem = Ed25519PrivateKey.generate()
            ephem_pub = ephem.public_key().public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
            ephem_kid = compute_key_id(ephem_pub)
            live_payload = {
                "certificate_schema": "4.6.2",
                "canonicalization": CANONICALIZATION_JCS,
                "cert_id": "CERT_ALSI_PUB_CI_TEST",
                "certification_level": "demo",
                "evaluation_scope": "LIVE QUICK-CHECK DEMO (3-5 eps)",
                "verdict": "LIVE_QUICK_CHECK_DEMO_PASS",
                "pass_rate": 1.0,
            }
            live_sha = canonical_payload_sha256(live_payload, mode=CANONICALIZATION_JCS)
            live_sig = base64.b64encode(ephem.sign(signing_message(live_sha, mode=CANONICALIZATION_JCS))).decode("ascii")
            live_cert = {
                **live_payload,
                "canonical_payload_sha256": live_sha,
                "signature_algorithm": "Ed25519",
                "signature_key_id": ephem_kid,
                "signature_b64": live_sig,
                "signed_at_utc": "2027-01-02T05:00:00Z",
            }
            ok_pin, rep_pin = verify_certificate_dict({"certificate": live_cert}, ephem_pub, allow_unpinned=False)
            self.assertFalse(ok_pin)
            self.assertTrue(any("pin mismatch" in e.lower() for e in rep_pin["errors"]))

            ok_live, rep_live = verify_certificate_dict({"certificate": live_cert}, ephem_pub, allow_unpinned=True)
            self.assertTrue(ok_live, msg=str(rep_live))
            self.assertEqual(rep_live["format"], "live_certify_cloud_v4.6.2")
            self.assertEqual(rep_live["canonicalization"], CANONICALIZATION_JCS)
            self.assertEqual(rep_live["warnings"], [])
            ok_live_ossl, _ = verify_certificate_dict(live_cert, ephem_pub, allow_unpinned=True, force_openssl=True)
            self.assertTrue(ok_live_ossl)
        except ImportError:
            pass

        # Real RFC 3161 .tsr verification against latest manifest
        manifests = sorted((REPO_ROOT / "keys").glob("RELEASE_MANIFEST_v*.sha256"))
        if manifests:
            latest = manifests[-1]
            tsr = latest.with_suffix(".sha256.tsr")
            if tsr.is_file():
                ok_tsr, rep_tsr = verify_rfc3161_tsr(latest, tsr)
                self.assertTrue(ok_tsr, msg=str(rep_tsr))

    def test_repro_runner_exposes_all_15_onnx_suites(self) -> None:
        import ast

        tree = ast.parse((REPO_ROOT / "repro" / "run_suite.py").read_text(encoding="utf-8"))
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "SUITES":
                if isinstance(node.value, ast.Dict):
                    for k in node.value.keys:
                        if isinstance(k, ast.Constant) and isinstance(k.value, str):
                            found.add(k.value)
        expected = {
            "S01", "S02", "S03", "S05", "S06",
            "S07", "S08", "S09", "S10", "S11",
            "S12", "S13", "S14", "S15", "S16",
        }
        self.assertEqual(found, expected)

    def test_all_json_files_valid(self) -> None:
        json_files = sorted(REPO_ROOT.rglob("*.json"))
        self.assertGreaterEqual(len(json_files), 30)
        for jf in json_files:
            if ".git/" in str(jf):
                continue
            with self.subTest(file=str(jf.relative_to(REPO_ROOT))):
                data = json.loads(jf.read_text(encoding="utf-8"))
                self.assertIsInstance(data, (dict, list))

    def test_all_github_workflows_and_yaml_valid(self) -> None:
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML not installed")
        wf_files = sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml"))
        self.assertGreaterEqual(len(wf_files), 2)
        for wf in wf_files:
            with self.subTest(file=str(wf.relative_to(REPO_ROOT))):
                doc = yaml.safe_load(wf.read_text(encoding="utf-8"))
                self.assertIsInstance(doc, dict)
                self.assertIn("jobs", doc)
                for job_id, job in doc["jobs"].items():
                    self.assertNotIn(
                        "fail-fast",
                        job,
                        msg=f"{wf.name}: 'fail-fast' must be nested under 'strategy', not job '{job_id}'",
                    )

    def test_zero_secrets_or_personal_emails(self) -> None:
        text_exts = {".md", ".json", ".txt", ".sh", ".py", ".yml", ".yaml", ".cff"}
        for fp in sorted(REPO_ROOT.rglob("*")):
            if not fp.is_file() or ".git/" in str(fp) or "__pycache__" in fp.parts:
                continue
            if fp.suffix not in text_exts:
                continue
            rel = fp.relative_to(REPO_ROOT)
            content = fp.read_text(encoding="utf-8", errors="ignore")
            if fp != Path(__file__).resolve():
                for pat in FORBIDDEN_SECRET_PATTERNS:
                    self.assertIsNone(
                        pat.search(content),
                        msg=f"Forbidden secret pattern {pat.pattern} found in {rel}",
                    )
            for m in EMAIL_EXTRACT_RE.finditer(content):
                local_part = m.group(1).strip().lower()
                domain_part = m.group(2).replace(r"\.", ".").strip().lower()
                canonical = f"{local_part}@{domain_part}"
                digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
                self.assertNotIn(
                    digest,
                    BLOCKED_EMAIL_SHA256S,
                    msg=f"Blocked personal email hash matched in {rel}",
                )
                self.assertNotIn(
                    domain_part,
                    BLOCKED_PERSONAL_EMAIL_DOMAINS,
                    msg=f"Personal email domain '{domain_part}' leaked in {rel}",
                )

    def test_zero_local_home_paths_anywhere(self) -> None:
        text_exts = {".md", ".json", ".txt", ".sh", ".py", ".yml", ".yaml", ".cff"}
        for fp in sorted(REPO_ROOT.rglob("*")):
            if not fp.is_file() or ".git/" in str(fp) or "__pycache__" in fp.parts:
                continue
            if fp == Path(__file__).resolve():
                continue
            if fp.suffix not in text_exts:
                continue
            rel = fp.relative_to(REPO_ROOT)
            content = fp.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(
                HOST_HOME_PATH_RE.search(content),
                msg=f"Host path leak detected in {rel}",
            )

    def test_zero_internal_agent_handles(self) -> None:
        text_exts = {".md", ".json", ".txt", ".sh", ".py", ".yml", ".yaml", ".cff"}
        for fp in sorted(REPO_ROOT.rglob("*")):
            if not fp.is_file() or ".git/" in str(fp) or "__pycache__" in fp.parts:
                continue
            if fp == Path(__file__).resolve():
                continue
            if fp.suffix not in text_exts:
                continue
            rel = fp.relative_to(REPO_ROOT)
            content = fp.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(
                WORKER_PREFIX_RE.search(content),
                msg=f"Internal worker handle detected in {rel}",
            )
            for m in HANDLE_TOKEN_RE.finditer(content):
                tok = (m.group(1) or m.group(2) or "").strip().lower()
                if not tok:
                    continue
                digest = hashlib.sha256(tok.encode("utf-8")).hexdigest()
                self.assertNotIn(
                    digest,
                    BLOCKED_HANDLE_SHA256S,
                    msg=f"Blocked internal workflow handle matched in {rel}",
                )

    def test_markdown_internal_links_resolve(self) -> None:
        for md in sorted(REPO_ROOT.glob("*.md")):
            txt = md.read_text(encoding="utf-8")
            for m in re.finditer(r"\[[^\]]+\]\(([^)#]+)", txt):
                href = m.group(1).strip()
                if href.startswith(("http://", "https://", "mailto:")):
                    continue
                target = (md.parent / href).resolve()
                self.assertTrue(
                    target.exists(),
                    msg=f"Broken relative link '{href}' in {md.name}",
                )

    def test_zero_legacy_reviewer_field_names(self) -> None:
        legacy_field_re = re.compile(r"\b(?:co_auditor|reality_advocate_ref)\b")
        exempt = {"CHANGELOG.md", "RELEASE_NOTES_v4.6.2.md", "test_release_integrity.py"}
        text_exts = {".md", ".json", ".txt", ".sh", ".py", ".yml", ".yaml", ".cff"}
        for fp in sorted(REPO_ROOT.rglob("*")):
            if not fp.is_file() or ".git/" in str(fp) or "__pycache__" in fp.parts:
                continue
            if fp.suffix not in text_exts or fp.name in exempt:
                continue
            content = fp.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(
                legacy_field_re.search(content),
                msg=f"Legacy reviewer field found in {fp.relative_to(REPO_ROOT)}",
            )

    def test_required_engineering_docs_exist(self) -> None:
        for req in [
            "README.md",
            "ARCHITECTURE.md",
            "REPRODUCIBILITY.md",
            "SECURITY.md",
            "CONTRIBUTING.md",
            "CHANGELOG.md",
            "CITATION.cff",
            "Makefile",
            "LICENSE",
            "verify_locks.sh",
            "rfc8785_jcs.py",
            "RELEASE_NOTES_v4.6.1.md",
            "RELEASE_NOTES_v4.6.2.md",
            "docs/ALSI_Labs_Technical_Report_v4.6.1_2026.pdf",
            "docs/COMPETITIVE_LANDSCAPE.md",
            "docs/PARQUET_SCHEMA.md",
            "docs/parquet_schema_spec.json",
            ".github/workflows/verify-locks.yml",
            ".github/workflows/nightly-15-suites.yml",
            "tests/test_rfc8785_jcs.py",
            "tests/test_parquet_schema.py",
            "tests/jcs_cross_lang/verify_jcs.mjs",
            "tests/jcs_cross_lang/verify_jcs.go",
        ]:
            self.assertTrue((REPO_ROOT / req).is_file(), msg=f"Missing required engineering file: {req}")


if __name__ == "__main__":
    unittest.main()
