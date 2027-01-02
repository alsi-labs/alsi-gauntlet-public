"""Zero-dependency cryptographic, schema, and hygiene integrity tests for alsi-gauntlet-public."""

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

EMAIL_EXTRACT_RE = re.compile(r"\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\\?\.[A-Za-z]{2,})\b")
HOST_HOME_PATH_RE = re.compile(r"(?:workspace/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+)")
INTERNAL_AGENT_HANDLE_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])@(?:automated_audit_verifier|independent_review_gate|failure_analysis_team[a-z0-9_-]*|locomotion_engineering_team|worker-[a-z0-9_-]+)"
    r"|\b(?:automated_audit_verifier|independent_review_gate|failure_analysis_team|engineering_team)\b",
    re.IGNORECASE,
)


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
        self.assertGreaterEqual(summary["total"], 35)
        self.assertEqual(summary["failed"], 0)

        # Negative test: 1-field mutation MUST fail verification
        import copy, sys
        sys.path.insert(0, str(REPO_ROOT))
        from verify_cert import verify_certificate_dict

        pub = (REPO_ROOT / "keys" / "alsi-signing-key.pub").read_bytes()
        sample = json.loads((REPO_ROOT / "results" / "fleet_v4" / "cert_s02_g1_loco_apex.json").read_text(encoding="utf-8"))
        tampered = copy.deepcopy(sample)
        tampered["ood_evaluation"]["passed"] = 999
        ok, rep = verify_certificate_dict(tampered, pub)
        self.assertFalse(ok)
        self.assertTrue(any("tamper" in e.lower() for e in rep["errors"]))

    def test_all_json_files_valid(self) -> None:
        json_files = sorted(REPO_ROOT.rglob("*.json"))
        self.assertGreaterEqual(len(json_files), 30)
        for jf in json_files:
            if ".git/" in str(jf):
                continue
            with self.subTest(file=str(jf.relative_to(REPO_ROOT))):
                data = json.loads(jf.read_text(encoding="utf-8"))
                self.assertIsInstance(data, (dict, list))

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
                msg=f"Host home path leak detected in {rel}",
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
                INTERNAL_AGENT_HANDLE_RE.search(content),
                msg=f"Internal workflow handle leak detected in {rel}",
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
            "RELEASE_NOTES_v4.5.0.md",
            "docs/ALSI_Labs_Technical_Report_v45_2026.pdf",
            ".github/workflows/verify-locks.yml",
        ]:
            self.assertTrue((REPO_ROOT / req).is_file(), msg=f"Missing required engineering file: {req}")


if __name__ == "__main__":
    unittest.main()
