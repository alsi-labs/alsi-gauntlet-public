# Contributing to `alsi-gauntlet-public`

Thank you for your interest in independent, tamper-evident Physical AI verification.

## 1. Core Engineering Rules

1. **Never modify sealed lock files or sealed judges:** Everything covered by `judge/GAUNTLET_LOCK.sha256` or `results/**/LOCK.sha256` is cryptographically immutable. New evaluation protocols must be introduced under a new wave/directory with a fresh lock manifest sealed *before* policy training.
2. **100% Commercial GREEN Licenses Only:** Submissions must use permissive open licenses (`MIT`, `Apache-2.0`, `BSD-3-Clause`). Code or weights under `GPL`, `AGPL`, or `CC-BY-NC` cannot be accepted.
3. **Radical Honesty & Zero Score Masking:** Report exact pass/fail counts, Wilson 95% confidence intervals, physics compliance counts, and honest solver/model failure modes verbatim.
4. **TRL Ceiling:** Simulation benchmarks must explicitly state the **TRL 4.0** ceiling until backed by physical hardware-in-the-loop logs.

## 2. Pre-Submission Quality Gates

Before opening a pull request, run the full local verification suite:

```bash
make check
```

All checks (`verify_locks.sh`, JSON schema validation, hygiene checks, and `unittest` suite) must pass with zero errors.
