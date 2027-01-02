"""Schema and enum normalization validator for ALSI Labs Parquet datasets (v4.6.2)."""

from __future__ import annotations

import json
import os
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = REPO_ROOT / "docs" / "parquet_schema_spec.json"


def validate_parquet_file(parquet_path: Path, spec: dict, expected_rows: int | None = None) -> None:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    if expected_rows is not None and table.num_rows != expected_rows:
        raise AssertionError(f"{parquet_path.name}: expected {expected_rows} rows, got {table.num_rows}")

    expected_cols = [(c["name"], c["type"]) for c in spec["columns"]]
    actual_cols = [(f.name, str(f.type)) for f in table.schema]
    if actual_cols != expected_cols:
        raise AssertionError(f"{parquet_path.name}: schema mismatch {actual_cols} != {expected_cols}")

    allowed_engines = set(spec["allowed_values"]["engine"])
    allowed_families = set(spec["allowed_values"]["physics_family"])
    eng_pat = re.compile(next(c["pattern"] for c in spec["columns"] if c["name"] == "engine"))
    fam_pat = re.compile(next(c["pattern"] for c in spec["columns"] if c["name"] == "physics_family"))

    for val in set(table["engine"].to_pylist()):
        if val not in allowed_engines or not eng_pat.match(str(val)):
            raise AssertionError(f"{parquet_path.name}: invalid engine value {val!r} (expected snake_case in {sorted(allowed_engines)})")

    for val in set(table["physics_family"].to_pylist()):
        if val not in allowed_families or not fam_pat.match(str(val)):
            raise AssertionError(f"{parquet_path.name}: invalid physics_family value {val!r} (expected {sorted(allowed_families)})")

    # Verify metrics_json parses cleanly on sample rows (first 25 + last 25)
    metrics_col = table["metrics_json"].to_pylist()
    for m_str in metrics_col[:25] + metrics_col[-25:]:
        parsed = json.loads(m_str)
        if not isinstance(parsed, dict):
            raise AssertionError(f"{parquet_path.name}: metrics_json entry is not a JSON object")


class TestParquetSchema(unittest.TestCase):
    def test_schema_spec_arithmetic_and_snake_case_rules(self) -> None:
        spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        self.assertEqual(spec["schema_version"], "4.6.2")
        counts = spec["table_row_counts"]
        part_sum = (
            counts["perturbation_500_episodes.parquet"]
            + counts["multiengine_matrix_episodes.parquet"]
            + counts["vla_benchmark_episodes.parquet"]
            + counts["pybullet_m1_drone_episodes.parquet"]
        )
        self.assertEqual(part_sum, spec["expected_total_rows"])
        self.assertEqual(counts["alsi_episodes_all_v46.parquet"], spec["expected_total_rows"])

        eng_pat = re.compile(next(c["pattern"] for c in spec["columns"] if c["name"] == "engine"))
        fam_pat = re.compile(next(c["pattern"] for c in spec["columns"] if c["name"] == "physics_family"))
        for eng in spec["allowed_values"]["engine"]:
            self.assertRegex(eng, eng_pat)
            self.assertNotIn(" ", eng)
            self.assertNotIn("(", eng)
        for fam in spec["allowed_values"]["physics_family"]:
            self.assertRegex(fam, fam_pat)
            self.assertNotIn(" ", fam)
            self.assertNotIn("(", fam)

        self.assertIn("pybullet_3_x_featherstone", spec["allowed_values"]["engine"])
        self.assertIn("Family3_Bullet", spec["allowed_values"]["physics_family"])

    def test_validate_parquet_files_when_present(self) -> None:
        spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        data_dir_env = os.environ.get("ALSI_PARQUET_DATA_DIR", "").strip()
        if not data_dir_env:
            return
        data_dir = Path(data_dir_env)
        if not data_dir.is_dir():
            self.fail(f"ALSI_PARQUET_DATA_DIR does not exist: {data_dir}")
        for fname, exp_rows in spec["table_row_counts"].items():
            fp = data_dir / fname
            self.assertTrue(fp.is_file(), msg=f"Missing Parquet file: {fp}")
            validate_parquet_file(fp, spec, expected_rows=exp_rows)


if __name__ == "__main__":
    unittest.main()
