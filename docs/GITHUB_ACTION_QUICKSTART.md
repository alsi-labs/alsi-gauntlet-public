# 5-Minute Plug-and-Play PR Gate (`alsi-certify` GitHub Action)

Add deterministic physics regression testing (MuJoCo 4.2 + ONNX Runtime CPU `OMP_NUM_THREADS=1`, Wilson 95% CIs, zero kinematic welds) to any robotics repository Pull Request in **5 minutes** at **$0 cloud GPU spend**.

---

## Step 1 — Copy This 18-Line Workflow into `.github/workflows/alsi-pr-gate.yml`

```yaml
name: ALSI Policy Verification Gate
on:
  pull_request:
    branches: [ main ]

jobs:
  verify-policy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Run ALSI 50-Episode OOD Verification
        uses: alsi-labs/alsi-gauntlet-public/.github/actions/alsi-certify@v4.6.2
        with:
          suite: S02                             # S01..S03, S05..S16 (e.g., S02 G1, S03 Go2, S07 SO-101, S14 UR10e)
          seeds: "0-49"                          # 50 deterministic OOD episodes (~60-90s CPU)
          onnx-path: "models/my_policy.onnx"     # Omit to run ALSI reference checkpoint
          adapter-spec: "adapter_spec.yaml"      # Optional obs/act scaling, clip, joint remap
          min-pass-rate: "70"
          out-json: "alsi_pr_report.json"

      - name: Archive Verification Report
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: alsi-pr-report
          path: alsi_pr_report.json
```

---

## Step 2 — Onboard Your Own Custom Robot in Hours (`RobotAdapterSpec`)

If your robot is not one of the 15 built-in suites, implement a `~50`-line subclass of [`adapters/base_adapter.py`](../adapters/base_adapter.py) plus a YAML spec conforming to [`adapters/robot_adapter_spec.schema.yaml`](../adapters/robot_adapter_spec.schema.yaml):

- **MuJoCo Menagerie Example (UR10e + ONNX):** [`adapters/examples/mujoco_menagerie_ur10e/`](../adapters/examples/mujoco_menagerie_ur10e/)
- **ROS 2 (`rclpy`) + HTTP/gRPC VLA Server Example:** [`adapters/examples/ros2_bimanual_bridge/`](../adapters/examples/ros2_bimanual_bridge/)

Supported policy runtimes: **`ONNX`**, **`TorchScript`**, and **`HTTP/gRPC` VLA servers**.

---

## Step 3 — Need Multi-Engine Cross-Family Audits or Custom Perturbations?

- **Public 3–5 ep quick-check sandbox:** `https://certify.alsilabs.com` (live RFC 8785 JCS + Ed25519)
- **4-Week Design Partner Pilot (on your own URDF/MJCF + policy, 100% IP retained):** book 25 min at `https://calendar.app.google/i2tR4Um6pQiYGqkz6` or email `javier@alsilabs.com`.
