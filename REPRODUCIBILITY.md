# Reproducibility & Verification Guide (`v4.6.0`)

Every result reported by ALSI Labs LLC is self-evaluated and packaged for independent offline and local reproduction at `$0` cloud cost.

---

## 1. Verify Locks, Ed25519 Signatures & Release Hygiene (CPU, < 10 s)

```bash
git clone https://github.com/alsi-labs/alsi-gauntlet-public.git
cd alsi-gauntlet-public
make check
```

This executes:
1. `bash verify_locks.sh` — verifies `judge/GAUNTLET_LOCK.sha256` (8/8 files) and all JSON/evidence digests.
2. `python3 verify_cert.py --pubkey keys/alsi-signing-key.pub results/` — verifies SHA-256 payload hashes and **Ed25519** signatures (`key_id: alsi-ed25519-17ca6f57b5eb0123`) across all `39/39` certificates (using `cryptography` or fallback `openssl pkeyutl`).
3. `python3 -m unittest discover -s tests -v` — verifies tamper-rejection, zero personal emails/paths, and zero internal agent handles.

You can cross-check the Ed25519 public key directly against our domain:
```bash
curl -sSL https://alsilabs.com/.well-known/alsi-signing-key.pub | diff -u - keys/alsi-signing-key.pub
```

---

## 2. Reproduce Live MuJoCo + ONNX Suites Locally (Docker or Python 3.12)

Ten complete open-license suites (`S07`–`S16`) run locally out of the box with pinned dependencies (`mujoco==4.2.0`, `onnxruntime==1.32.0`, `numpy==2.6.0`, `pillow==12.3.0`, `pyyaml==6.0.2`):

```bash
# Pinned CPU Docker container (GPU optional via --build-arg DEVICE=gpu)
docker build -t alsi/gauntlet .
docker run --rm alsi/gauntlet --suite S07 --seeds 0-49 --compare-published
docker run --rm alsi/gauntlet --suite S08 --seeds 0-49 --compare-published
docker run --rm alsi/gauntlet --suite S16 --seeds 0-49 --compare-published
```

To evaluate a custom policy with non-default observation/action mapping, supply `--adapter-spec`:
```bash
python3 repro/run_suite.py \
  --suite S08 \
  --seeds 0-49 \
  --onnx /path/to/your_policy.onnx \
  --adapter-spec repro/adapter_spec.example.yaml \
  --compare-published
```

---

## 3. Reproduce the 3rd Physics Family CPU Prototype (`PyBullet`)

```bash
python3 repro/pybullet_adapter_prototype.py --episodes 10
```
Executes the frozen `m1_drone_v4_apex.onnx` policy inside **PyBullet** (Bullet 3.x Featherstone LCP, completely independent from MuJoCo and Genesis) and writes `results/fortress_v45/pybullet_third_family_prototype.json` (`10/10 PASS`, `p50 ≈ 0.011 ms`).

---

## 4. Per-Episode Parquet Dataset (`7,810` Rows)

Raw episode-level outcomes (`suite`, `seed`, `engine`, `passed`, `metrics`, `failure_reason`) are published in Apache Parquet format on Hugging Face:
- **Dataset:** `https://huggingface.co/datasets/alsi-labs/alsi-apex-v45-benchmark`
  - `data/alsi_episodes_all_v46.parquet` (`7,810` rows)
  - `data/perturbation_500_episodes.parquet` (`6,000` rows)
  - `data/multiengine_matrix_episodes.parquet` (`400` rows)
  - `data/vla_benchmark_episodes.parquet` (`1,400` rows)

---

## 5. Statistical & Cryptographic Scope

- All binomial rates report exact **Wilson 95% confidence intervals**; multi-comparison families apply **Holm-Bonferroni** and **Benjamini-Hochberg FDR** (`docs/STATISTICAL_METHODOLOGY.md`).
- Fine-tuned checkpoints use **1 training seed** (`s2026`); CIs quantify evaluation-seed variance only.
- SHA-256 digests, Ed25519 signatures, and RFC 3161 timestamps prove **integrity and authorship of the evaluation record only**, not guaranteed physical hardware safety.
