"""Zero-dependency cryptographic, schema, and hygiene integrity tests for alsi-gauntlet-public."""

from __future__ import annotations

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
    re.compile(r"[REDACTED_PERSONAL_EMAIL]", re.IGNORECASE),
    re.compile(r"[REDACTED_PERSONAL_EMAIL]", re.IGNORECASE),
]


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

    def test_all_json_files_valid(self) -> None:
        json_files = sorted(REPO_ROOT.rglob("*.json"))
        self.assertGreaterEqual(len(json_files), 30)
        for jf in json_files:
            if ".git/" in str(jf):
                continue
            with self.subTest(file=str(jf.relative_to(REPO_ROOT))):
                data = json.loads(jf.read_text(encoding="utf-8"))
                self.assertIsInstance(data, (dict, list))

    def test_zero_secrets_or_private_pii(self) -> None:
        text_exts = {".md", ".json", ".txt", ".sh", ".py", ".yml", ".yaml", ".cff"}
        for fp in sorted(REPO_ROOT.rglob("*")):
            if not fp.is_file() or ".git/" in str(fp) or fp == Path(__file__).resolve():
                continue
            if fp.suffix not in text_exts:
                continue
            content = fp.read_text(encoding="utf-8", errors="ignore")
            for pat in FORBIDDEN_SECRET_PATTERNS:
                self.assertIsNone(
                    pat.search(content),
                    msg=f"Forbidden pattern {pat.pattern} found in {fp.relative_to(REPO_ROOT)}",
                )

    def test_zero_local_home_paths_outside_sealed_legacy_judge(self) -> None:
        for fp in sorted(REPO_ROOT.rglob("*")):
            if not fp.is_file() or ".git/" in str(fp) or fp == Path(__file__).resolve():
                continue
            rel = fp.relative_to(REPO_ROOT)
            # judge/ files are immutable byte-for-byte under GAUNTLET_LOCK.sha256
            if rel.parts and rel.parts[0] == "judge":
                continue
            if fp.suffix in {".md", ".json", ".txt", ".sh", ".yml", ".yaml", ".cff"}:
                content = fp.read_text(encoding="utf-8", errors="ignore")
                self.assertNotIn("/workspace", content, msg=f"Local path leak in {rel}")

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
