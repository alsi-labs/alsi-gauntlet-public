# Reproducibility & Verification Guide (`v4.6.2`)

Every result reported by ALSI Labs LLC is self-evaluated and packaged for independent offline and local reproduction at `$0` cloud cost.

---

## 1. Verify Locks, Pinned Ed25519 Signatures, RFC 3161 `.tsr` & Release Hygiene (CPU, < 10 s)

```bash
git clone https://github.com/alsi-labs/alsi-gauntlet-public.git
cd alsi-gauntlet-public
make check
```

This executes:
1. `bash verify_locks.sh` — verifies `judge/GAUNTLET_LOCK.sha256` (8/8 files) and all JSON/evidence digests.
2. `python3 verify_cert.py --all` — verifies SHA-256 payload hashes and **pinned Ed25519** signatures (`key_id: alsi-ed25519-17ca6f57b5eb0123`, public key PEM SHA-256 `a71606d565aefc9c38a3ca0c4d2df6454950121f324afbd42a2b38b18358fafd`) across all `40/40` certificates (both `cryptography` and hardened `--force-openssl` fallback checking `"Signature Verified Successfully"`).
3. `python3 verify_cert.py --verify-tsr keys/RELEASE_MANIFEST_v4.6.2.sha256 keys/RELEASE_MANIFEST_v4.6.2.sha256.tsr` — verifies the RFC 3161 FreeTSA timestamp cryptographically via `openssl ts -verify`.
4. `python3 -m unittest discover -s tests -v` — verifies RFC 8785 (JCS) official Appendix B vectors, Python/Node.js/Go cross-language signature invariance (`1.0` vs `1`, key order, whitespace, Unicode), Parquet 11-column schema validation, tamper-rejection, SPKI DER OID validation, live Certify Cloud `v4.6.2` format, zero personal emails/paths, and zero internal agent handles.

Verify a live Ed25519 certificate issued by `https://certify.alsilabs.com`:
```bash
curl -fsSL -X POST https://certify.alsilabs.com/api/v1/demo/certify \
  -H 'Content-Type: application/json' \
  -d '{"robot_id":"unitree-go2","n_episodes":3}' -o /tmp/live_cert.json
python3 verify_cert.py --pubkey-url https://alsilabs.com/.well-known/alsi-signing-key.pub /tmp/live_cert.json
```

---

## 2. Reproduce All 15/15 Live MuJoCo + ONNX Suites Locally (Docker or Python 3.12)

All **15/15 open-license ONNX control & dexterous suites (`S01, S02, S03, S05, S06, S07–S16`)** run locally out of the box with pinned dependencies (`mujoco==4.2.0`, `onnxruntime==1.32.0`, `numpy==2.6.0`, `pillow==12.3.0`, `pyyaml==6.0.2`, `cryptography==44.0.0`):

```bash
# Pinned CPU Docker container (GPU optional via --build-arg DEVICE=gpu)
docker build -t alsi/gauntlet:4.6.2 .
docker run --rm alsi/gauntlet:4.6.2 --suite S02 --seeds 0-4 --compare-published
docker run --rm alsi/gauntlet:4.6.2 --suite S03 --seeds 0-4 --compare-published
docker run --rm alsi/gauntlet:4.6.2 --suite S05 --seeds 0-4 --compare-published
docker run --rm alsi/gauntlet:4.6.2 --suite S07 --seeds 0-49 --compare-published
```

To evaluate a custom policy with non-default observation/action mapping, supply `--adapter-spec`:
```bash
python3 -m repro.run_suite \
  --suite S08 \
  --seeds 0-49 \
  --onnx /path/to/your_policy.onnx \
  --adapter-spec repro/adapter_spec.example.yaml \
  --compare-published
```

**Hardware Latency Reference:** Published single-thread ONNX latencies (`0.0061–0.2727 ms p95`) were profiled on `Intel Core 3 100U` (`OMP_NUM_THREADS=1`). Portable cross-CPU target is `< 1.0 ms p95` (virtualized x86_64 runners measure ~`0.66 ms p95` on `p2b_g1_locomanip_policy.onnx`).

---

## 3. Reproduce the 3rd Physics Family CPU Validation (`PyBullet` — M1 Drone Only)

```bash
python3 repro/pybullet_adapter_prototype.py --episodes 50
```
Executes the frozen `m1_drone_v4_apex.onnx` policy inside **PyBullet** (Bullet 3.x Featherstone LCP, completely independent from MuJoCo and Genesis) on seeds `[110001..110050]` and writes `results/fortress_v45/pybullet_third_family_prototype.json` (**50/50 PASS**, `100.0%`, Wilson 95% CI `[92.9%, 100.0%]`, `p50 = 0.0106 ms`). PyBullet is currently validated on M1 Drone only; the rest of the fleet is validated across 2 independent physics families (`MuJoCo/Newton/SolverSteel` + `Genesis`).

---

## 4. Per-Episode Parquet Dataset (`7,850` Exact Rows)

Raw episode-level outcomes (`suite`, `seed`, `engine`, `physics_family`, `passed`, `phys_ok`, `metrics_json`, `failure_reason`) are published in Apache Parquet format on Hugging Face (`6,000 + 400 + 1,400 + 50 = 7,850` exact):
- **Dataset:** `https://huggingface.co/datasets/alsi-labs/alsi-apex-v45-benchmark`
  - `data/alsi_episodes_all_v46.parquet` (`7,850` rows)
  - `data/perturbation_500_episodes.parquet` (`6,000` rows)
  - `data/multiengine_matrix_episodes.parquet` (`400` rows)
  - `data/vla_benchmark_episodes.parquet` (`1,400` rows)
  - `data/pybullet_m1_drone_episodes.parquet` (`50` rows)

---

## 5. Statistical & Cryptographic Scope

- Single proportions report exact **Wilson 95% confidence intervals**; pairwise differences report **Newcombe-Wilson hybrid intervals**; multi-comparison families apply **Holm-Bonferroni** and **Benjamini-Hochberg FDR** (`docs/STATISTICAL_METHODOLOGY.md`).
- Fine-tuned checkpoints use **1 training seed** (`s2026`); CIs quantify evaluation-seed variance only.
- SHA-256 digests, Ed25519 signatures, and RFC 3161 timestamps prove **integrity and authorship of the evaluation record only**, not guaranteed physical hardware safety.
