# ALSI Parquet Dataset Schema Specification (`v4.6.2`)

> **Historical Repository Name Notice:** The Hugging Face dataset repository [`alsi-labs/alsi-apex-v45-benchmark`](https://huggingface.co/datasets/alsi-labs/alsi-apex-v45-benchmark) retains its historical `v45` slug for permanent link stability; its published content is **`v4.6.2`** (`7,850` exact rows).

## Exact Row Accounting

| File (`data/`) | Rows | Scope |
|---|---:|---|
| `alsi_episodes_all_v46.parquet` | **7,850** | Unified archive (`6,000 + 400 + 1,400 + 50`) |
| `perturbation_500_episodes.parquet` | **6,000** | 500-ep nominal + 500-ep Simulated Perturbation Stress (`4,000`) + v4 baselines (`2,000`) |
| `multiengine_matrix_episodes.parquet` | **400** | 2-family multi-backend cross-engine matrix (`20`-ep cells) |
| `vla_benchmark_episodes.parquet` | **1,400** | Exploratory `n=50` Open-Weight Commercial VLA Benchmark (`P1B` + `V3_DEX`) |
| `pybullet_m1_drone_episodes.parquet` | **50** | Independent 3rd physics family (`Family3_Bullet` / `pybullet_3_x_featherstone`, M1 Drone only) |

## Column Schema (11 Columns, Uniform Across All 5 Files)

| Column | Arrow / Parquet Type | Nullable | Format / Allowed Values |
|---|---|---|---|
| `campaign` | `string` | No | Evaluation wave identifier |
| `suite` | `string` | No | Suite / benchmark task identifier |
| `model` | `string` | No | Policy / checkpoint identifier |
| `regime` | `string` | No | Evaluation regime (`nominal`, `torture`, `dr`, `extreme_visual_dr`, `cross_engine`, etc.) |
| `seed` | `int64` | No | Deterministic integer evaluation seed |
| `engine` | `string` | No | Strict lowercase `snake_case` (`^[a-z0-9_]+$`): `mujoco`, `mujoco_4_2_cpu_f64`, `mjwarp`, `steel`, `genesis`, `pybullet_3_x_featherstone` |
| `physics_family` | `string` | No | Strict `Family<N>_<Name>` (`^Family[0-9]+_[A-Za-z0-9_]+$`): `Family1_MuJoCo`, `Family1_MuJoCo_GPU_Warp`, `Family1_MuJoCo_GPU_Steel`, `Family2_Genesis_Independent`, `Family3_Bullet` |
| `passed` | `bool` | No | Binary task pass outcome |
| `phys_ok` | `bool` | No | Real-physics integrity pass (`neq=0`, 0 welds, 0 teleports) |
| `metrics_json` | `string` | No | Valid JSON string of per-episode metrics |
| `failure_reason` | `string` | Yes | Empty/null on pass; structured failure tag on failure |

Machine-readable specification: [`docs/parquet_schema_spec.json`](parquet_schema_spec.json) (enforced by [`tests/test_parquet_schema.py`](../tests/test_parquet_schema.py)).
