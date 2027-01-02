"""Official RFC 8785 (JCS) test vectors, cross-language Python/Node.js/Go verification, and legacy compat tests."""

from __future__ import annotations

import base64
import copy
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from rfc8785_jcs import canonicalize, canonicalize_str  # noqa: E402
from verify_cert import (  # noqa: E402
    CANONICALIZATION_JCS,
    CANONICALIZATION_LEGACY,
    canonical_payload_bytes,
    canonical_payload_sha256,
    compute_key_id,
    signing_message,
    verify_certificate_dict,
)


class TestRFC8785JCS(unittest.TestCase):
    def test_official_rfc8785_appendix_b_numbers(self) -> None:
        vectors = [
            (0.0, "0"),
            (-0.0, "0"),
            (0, "0"),
            (1.0, "1"),
            (1, "1"),
            (4.50, "4.5"),
            (2e-3, "0.002"),
            (333333333.33333329, "333333333.3333333"),
            (1e30, "1e+30"),
            (1e20, "100000000000000000000"),
            (1e21, "1e+21"),
            (1e-6, "0.000001"),
            (1e-7, "1e-7"),
            (0.000000000000000000000000001, "1e-27"),
            (5e-324, "5e-324"),
            (1.7976931348623157e+308, "1.7976931348623157e+308"),
            (-1.7976931348623157e+308, "-1.7976931348623157e+308"),
            (9007199254740991, "9007199254740991"),
            (-9007199254740991, "-9007199254740991"),
        ]
        for value, expected in vectors:
            with self.subTest(value=value):
                self.assertEqual(canonicalize_str(value), expected)

        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                canonicalize_str(bad)

    def test_official_rfc8785_section_323_utf16_sorting(self) -> None:
        raw = {
            "\u20ac": "Euro Sign",
            "\r": "Carriage Return",
            "1": "One",
            "\u0080": "Control",
            "\ufb33": "Hebrew Letter Dalet With Dagesh",
            "\U0001f600": "Emoji: Grinning Face",
            "\u00f6": "Latin Small Letter O With Diaeresis",
        }
        expected = (
            '{"\\r":"Carriage Return",'
            '"1":"One",'
            '"\u0080":"Control",'
            '"\u00f6":"Latin Small Letter O With Diaeresis",'
            '"\u20ac":"Euro Sign",'
            '"\U0001f600":"Emoji: Grinning Face",'
            '"\ufb33":"Hebrew Letter Dalet With Dagesh"}'
        )
        self.assertEqual(canonicalize_str(raw), expected)

    def test_official_rfc8785_section_3222_string_escaping_and_surrogates(self) -> None:
        obj = {"str": "\u20ac$\x0f\nA'\"\\/\x08\x0c\r\t"}
        self.assertEqual(
            canonicalize_str(obj),
            '{"str":"\u20ac$\\u000f\\nA\'\\"\\\\/\\b\\f\\r\\t"}',
        )
        with self.assertRaises(ValueError):
            canonicalize_str("\ud800")

    def test_float_int_key_order_whitespace_unicode_invariance_and_tamper_rejection(self) -> None:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        priv = Ed25519PrivateKey.generate()
        pub_pem = priv.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        kid = compute_key_id(pub_pem)

        payload = {
            "certificate_schema": "4.6.2",
            "canonicalization": CANONICALIZATION_JCS,
            "cert_id": "CERT_JCS_TEST_001",
            "pass_rate": 1.0,
            "passed": 50,
            "zero_neg": -0.0,
            "unicode_note": "café € 🤖 דּ / path",
            "nested": {"b": 100.0, "a": 0.0020},
        }
        sha = canonical_payload_sha256(payload, mode=CANONICALIZATION_JCS)
        sig_b64 = base64.b64encode(priv.sign(signing_message(sha, mode=CANONICALIZATION_JCS))).decode("ascii")
        cert = {
            **payload,
            "canonical_payload_sha256": sha,
            "signature_algorithm": "Ed25519",
            "signature_key_id": kid,
            "signature_b64": sig_b64,
            "signed_at_utc": "2027-01-02T05:00:00Z",
        }

        ok, rep = verify_certificate_dict(cert, pub_pem, allow_unpinned=True)
        self.assertTrue(ok, msg=str(rep))
        self.assertEqual(rep["canonicalization"], CANONICALIZATION_JCS)
        self.assertEqual(rep["warnings"], [])

        # 1.0 -> 1, -0.0 -> 0, 100.0 -> 100, reversed key order, pretty-printed whitespace MUST STILL PASS
        equivalent = {
            "signed_at_utc": cert["signed_at_utc"],
            "signature_b64": cert["signature_b64"],
            "signature_key_id": cert["signature_key_id"],
            "signature_algorithm": cert["signature_algorithm"],
            "canonical_payload_sha256": cert["canonical_payload_sha256"],
            "nested": {"a": 2e-3, "b": 100},
            "unicode_note": "café € 🤖 דּ / path",
            "zero_neg": 0,
            "passed": 50.0,
            "pass_rate": 1,
            "cert_id": "CERT_JCS_TEST_001",
            "canonicalization": CANONICALIZATION_JCS,
            "certificate_schema": "4.6.2",
        }
        reserialized_ws = json.loads(json.dumps(equivalent, indent=4, ensure_ascii=False))
        ok_eq, rep_eq = verify_certificate_dict(reserialized_ws, pub_pem, allow_unpinned=True)
        self.assertTrue(ok_eq, msg=str(rep_eq))

        # Changing any single value MUST FAIL
        tampered = copy.deepcopy(equivalent)
        tampered["pass_rate"] = 0.99
        ok_bad, rep_bad = verify_certificate_dict(tampered, pub_pem, allow_unpinned=True)
        self.assertFalse(ok_bad)
        self.assertTrue(any("tamper" in e.lower() for e in rep_bad["errors"]))

        # Downgrade attack (removing canonicalization field to force legacy V1) MUST FAIL
        downgraded = copy.deepcopy(cert)
        del downgraded["canonicalization"]
        ok_down, _ = verify_certificate_dict(downgraded, pub_pem, allow_unpinned=True)
        self.assertFalse(ok_down)

    def test_legacy_v1_schema_accepted_with_explicit_warning(self) -> None:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        priv = Ed25519PrivateKey.generate()
        pub_pem = priv.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        kid = compute_key_id(pub_pem)
        legacy_payload = {
            "certificate_schema": "4.6.1",
            "cert_id": "CERT_LEGACY_V1",
            "pass_rate": 1.0,
        }
        sha_v1 = canonical_payload_sha256(legacy_payload, mode=CANONICALIZATION_LEGACY)
        sig_v1 = base64.b64encode(priv.sign(signing_message(sha_v1, mode=CANONICALIZATION_LEGACY))).decode("ascii")
        legacy_cert = {
            **legacy_payload,
            "canonical_payload_sha256": sha_v1,
            "signature_algorithm": "Ed25519",
            "signature_key_id": kid,
            "signature_b64": sig_v1,
            "signed_at_utc": "2027-01-01T23:00:00Z",
        }
        ok, rep = verify_certificate_dict(legacy_cert, pub_pem, allow_unpinned=True)
        self.assertTrue(ok, msg=str(rep))
        self.assertTrue(rep["legacy_schema"])
        self.assertTrue(any("LEGACY_SCHEMA_WARNING" in w for w in rep["warnings"]))

    def test_cross_language_python_nodejs_and_go_verification(self) -> None:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        priv = Ed25519PrivateKey.generate()
        pub_pem = priv.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        kid = compute_key_id(pub_pem)
        body = {
            "certificate_schema": "4.6.2",
            "canonicalization": CANONICALIZATION_JCS,
            "cert_id": "CERT_CROSS_LANG_001",
            "pass_rate": 1.0,
            "passed": 50,
            "metrics": {"latency_ms": 0.0168, "zero": -0.0, "big": 1e20, "small": 1e-7},
            "unicode_keys": {"\ufb33": "hebrew", "\U0001f600": "emoji", "\u20ac": "euro", "1": "one"},
        }
        sha = canonical_payload_sha256(body, mode=CANONICALIZATION_JCS)
        sig_b64 = base64.b64encode(priv.sign(signing_message(sha, mode=CANONICALIZATION_JCS))).decode("ascii")
        cert = {
            **body,
            "canonical_payload_sha256": sha,
            "signature_algorithm": "Ed25519",
            "signature_key_id": kid,
            "signature_b64": sig_b64,
            "signed_at_utc": "2027-01-02T05:00:00Z",
        }

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cert_f = tdp / "cert.json"
            pub_f = tdp / "pub.pem"
            cert_f.write_text(json.dumps(cert, indent=2, ensure_ascii=False), encoding="utf-8")
            pub_f.write_bytes(pub_pem)

            # 1. Node.js cross-language verify + re-serialize + Python re-verify
            node_bin = shutil.which("node")
            self.assertIsNotNone(node_bin, "Node.js is required for cross-language JCS test")
            node_out_f = tdp / "from_node.json"
            res_node = subprocess.run(
                [node_bin, str(REPO_ROOT / "tests" / "jcs_cross_lang" / "verify_jcs.mjs"), str(cert_f), str(pub_f), str(node_out_f)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_node.returncode, 0, msg=res_node.stdout + "\n" + res_node.stderr)
            ok_py_from_node, rep_pn = verify_certificate_dict(
                json.loads(node_out_f.read_text(encoding="utf-8")), pub_pem, allow_unpinned=True
            )
            self.assertTrue(ok_py_from_node, msg=str(rep_pn))

            # 2. Go cross-language verify + re-serialize + Python re-verify (runs when `go` is installed, e.g., CI)
            go_bin = shutil.which("go")
            if go_bin:
                go_out_f = tdp / "from_go.json"
                res_go = subprocess.run(
                    [go_bin, "run", str(REPO_ROOT / "tests" / "jcs_cross_lang" / "verify_jcs.go"), str(cert_f), str(pub_f), str(go_out_f)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res_go.returncode, 0, msg=res_go.stdout + "\n" + res_go.stderr)
                ok_py_from_go, rep_pg = verify_certificate_dict(
                    json.loads(go_out_f.read_text(encoding="utf-8")), pub_pem, allow_unpinned=True
                )
                self.assertTrue(ok_py_from_go, msg=str(rep_pg))
                # Cross-check: Node.js must also verify Go's re-serialized output!
                res_node_go = subprocess.run(
                    [node_bin, str(REPO_ROOT / "tests" / "jcs_cross_lang" / "verify_jcs.mjs"), str(go_out_f), str(pub_f)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res_node_go.returncode, 0, msg=res_node_go.stdout + "\n" + res_node_go.stderr)


if __name__ == "__main__":
    unittest.main()
