# SO-101 Hardware-Ready Software Bridge (Mock-Verified, TRL 4) — Physical Sim-to-Real Publication Protocol (`v4.6.2`)

> **Strict TRL Status (`v4.6.2`):** **`TRL 4 (simulation-validated)`**. The software inference bridge, camera pipeline, and safety watchdogs have been verified with `--mock-hardware` and against MuJoCo 4.2 (`S07_SO101_VLA_MULTITASK`: `88/100 = 88.0%`, 95% Wilson CI `[80.2%, 93.0%]`, `100/100` physics-clean). **No physical hardware-in-the-loop claim (`TRL 5+`) is made until the 50-episode bench protocol below is executed on assembled physical SO-101 arms and published with signed cryptographic proof.**

---

## 1. Dual-Arm Bench Hardware Specification (`DIY ~$618` Reference or Assembled Dual-Kit)

Both DIY-printed (`~$618` BOM below) and factory-assembled dual `SO-101` bench kits (2× `Follower` arms with `1/345` gear ratio on matching voltage rails, 1 overhead + 2 wrist `1080p` UVC cameras, 7-port powered USB 3.0 hub, physical latching DC E-Stop, C-clamps, matte workbench mat, and 4 cm target/distractor cubes) are supported by `deploy_s07_physical.py` provided **both Follower arms share identical servo voltage (`7.4 V` or `12 V` — never mix rails)**.

| # | Component | Spec / Model | Qty | Est. Unit (USD) | Subtotal (USD) | Source Notes |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| 1 | Smart Serial Bus Servos | Feetech STS3215 (7.4 V, 30 kg·cm, 12-bit magnetic encoder) | 12 | $24.00 | $288.00 | 6 per arm (5 joints + 1 gripper); verify 7.4 V variant |
| 2 | USB-to-TTL Servo Bus Adapters | Waveshare / Feetech FE-URT-1 (CH340/CP2102, 1 Mbps) | 2 | $14.00 | $28.00 | Dedicated bus per arm (`/dev/so101_left`, `/dev/so101_right`) |
| 3 | Regulated Power Supplies | 7.4 V–8.4 V, 6 A DC PSU (5.5×2.1 mm barrel) | 2 | $22.00 | $44.00 | Isolated supply per arm to avoid brownout under peak load |
| 4 | Hardware E-Stop Inline Switch | Latching mushroom E-stop + dual-channel DC relay cutoff | 1 | $28.00 | $28.00 | Cuts servo power rails physically without killing host PC |
| 5 | Overhead & Wrist UVC Webcams | 1080p @ 30 fps manual-focus/exposure UVC USB cameras | 3 | $32.00 | $96.00 | 1 overhead fixed mount + 2 lightweight wrist-mounted cameras |
| 6 | Powered USB 3.0 Hub + Cables | 7-port powered USB 3.0 hub + short shielded USB-C/A leads | 1 | $34.00 | $34.00 | Prevents UVC bandwidth starvation across 3 simultaneous streams |
| 7 | 3D-Printed Structural Parts | PETG / PLA+ filament (2 spools) for `SO-ARM101` STL pack | 2 | $24.00 | $48.00 | 40% gyroid infill, 4 perimeters, 0.20 mm layer height |
| 8 | Fasteners, Bearings & Clamps | M2/M2.5/M3 stainless kit, brass heat-set inserts, C-clamps | 1 | $32.00 | $32.00 | Rigid table clamping prevents base drift during bimanual transfer |
| 9 | Calibration & Task Props | Matte dark workbench mat, printed ChArUco board, 4 cm cubes + distractor | 1 | $20.00 | $20.00 | Matches `S07` object geometry (40 mm blocks, high-contrast colors) |
| **Total** | **Complete Dual-Arm Bench Kit** | **Ready for 50-Episode Physical Sim-to-Real Trial** | — | — | **~$618.00** | *Prices reflect standard retail estimates; excludes existing Linux host PC* |

---

## 2. Mechanical Assembly & 5-Minute Calibration Checklist

1. **Servo ID Assignment (Before Mechanical Assembly):**
   - Connect one servo at a time to the Waveshare bus adapter and assign IDs `1..6` (`shoulder_pan=1`, `shoulder_lift=2`, `elbow_flex=3`, `wrist_flex=4`, `wrist_roll=5`, `gripper=6`) at `1,000,000 bps` for each arm.
   - Bind deterministic Linux device symlinks via udev (`/dev/so101_left`, `/dev/so101_right`) using USB serial numbers so arm indices never swap on reboot.
2. **Mechanical Homing & Safe Torque Caps:**
   - Center each servo at tick `2048` (`0.0 rad`) before tightening horns.
   - Verify mechanical end-stops manually with torque disabled (`Torque Enable = 0`), record exact `[min_tick, max_tick]` into `so101_calibration.json`, and cap initial torque limit to `50%` (`500/1000`) for dry-run verification.
3. **3-Camera Optical Setup & Intrinsics Calibration:**
   - Mount overhead camera centered above the workspace (`~0.55–0.65 m` height, zero autofocus, fixed exposure & white balance) and wrist cameras on both forearm brackets.
   - Capture 15–20 ChArUco board frames per camera and verify reprojection error `< 0.5 px`. Confirm `top`, `wrist_left`, and `wrist_right` mappings visually before enabling servo torque.
4. **Dry-Run Pre-Flight Check (`TRL 4` Software Bridge):**
   ```bash
   python3 hardware/so101/deploy_s07_physical.py \
     --onnx /path/to/d3_so101_vla_multitask.onnx \
     --mock-hardware --episodes 3 --out-dir ./dryrun_logs
   ```

---

## 3. Standardized 50-Episode Physical Evaluation Protocol (`S07` Sim-to-Real)

To compare directly against the simulated `S07_SO101_VLA_MULTITASK` baseline (`88/100 = 88.0%`, Wilson 95% CI `[80.2%, 93.0%]`):

- **Sample size:** `n = 50` consecutive physical episodes (never cherry-pick or discard failed episodes).
- **Task split:** Cycle strictly across all 3 tasks matching `S07`:
  - `T0` (17 episodes): Right-arm pick & place target cube to goal zone while leaving distractor untouched.
  - `T1` (17 episodes): Left-arm pick & place target cube to goal zone while leaving distractor untouched.
  - `T2` (16 episodes): Bimanual coordinated transfer / dual-zone placement with distractor untouched.
- **Pose & Lighting Protocol:** Pre-generate 50 deterministic object grid positions `(x, y, yaw)` and distractor offsets BEFORE starting Episode 1 (`physical_eval_plan_50ep.json`, locked with SHA-256). Include 25 nominal studio-lighting episodes and 25 natural/side-lighting episodes.
- **Strict Binary Pass Criterion (per episode):**
  1. Target object cleanly grasped, transported, and settled inside target zone (`<= 30 mm` from marker center, `>= 1.0 s` stationary after gripper release).
  2. Distractor displacement `<= 20 mm` (zero distractor grasp or tip-over).
  3. Zero hardware E-stop triggers, zero servo overload faults, zero table/self collisions.
  4. Control loop maintained `>= 20 Hz` with ONNX CPU latency `< 5 ms`.
- **Mandatory Failure Taxonomy (log exactly one primary cause on every failed episode):**
  - `F1_GRASP_MISS` — gripper closes without securing target object (visual/kinematic offset).
  - `F2_IN_TRANSIT_SLIP` — object grasped but slips out during motion (friction/backlash/torque).
  - `F3_DISTRACTOR_CONTACT` — arm or gripper contacts/moves distractor `> 20 mm`.
  - `F4_LATENCY_OR_OSCILLATION` — control delay, servo backlash, or resonant oscillation aborts task.
  - `F5_CAMERA_LIGHTING_SHIFT` — glare, shadow, or occlusion causes policy divergence.
  - `F6_HARDWARE_FAULT_OR_ESTOP` — servo timeout, brownout, limit violation, or operator E-stop.

---

## 4. Uncut Single-Take Video Recording Guide

1. **Zero Hidden Cuts:** Record every continuous batch of 10 episodes (or the full 50-episode session) in **one unedited `1920x1080 @ 30 fps` H.264 MP4** (`<= 12 Mbps`, AAC audio enabled) using an external tripod camera framing the entire dual-arm workspace, operator E-stop hand, and a physical stopwatch/clock (plus live UTC terminal timestamp visible in frame).
2. **Mandatory Pre-Roll Slate (`5–10 s`):** Show the terminal running `sha256sum d3_so101_vla_multitask.onnx`, `sha256sum physical_eval_plan_50ep.json`, and `date -u` BEFORE Episode 1 begins.
3. **Verbal/Overlay Episode Counter:** Announce and log `EPISODE k/50 — TASK T{i} — PASS/FAIL (F#)` after each trial without stopping recording.
4. **Honest Publication Rule:** Publish the full unedited video link + video SHA-256 alongside the completed `SIM_VS_REAL_REPORT_TEMPLATE.md`, per-episode Parquet file (`so101_physical_50ep.parquet`), and Ed25519 + RFC 3161 signed certificate — including **all failed trials**. Only after passing physical bench evaluation does the policy advance from **`TRL 4`** to **`TRL 5 (hardware bench validated)`**.

---

## 5. Publication Signing, Timestamping & Verification Workflow (`RFC 8785 JCS + Ed25519 + RFC 3161`)

Once `deploy_s07_physical.py` finishes all 50 consecutive physical trials and writes `physical_eval_results_50ep.json` plus `so101_physical_50ep.parquet`, seal the study for publication using the exact ALSI `v4.6.2` cryptographic pipeline (private key stays strictly off-repo at `~/.config/alsi-labs/keys/alsi_cert_ed25519.pem`):

```bash
# 1. Hash raw physical artifacts (uncut MP4, locked 50-ep plan, calibration, ONNX, Parquet)
sha256sum \
  d3_so101_vla_multitask.onnx \
  physical_eval_plan_50ep.json \
  so101_calibration.json \
  so101_physical_50ep_uncut_1080p.mp4 \
  so101_physical_50ep.parquet > results/hardware_so101/SO101_TRL5_ARTIFACTS.sha256

# 2. Sign the physical benchmark certificate with RFC 8785 (JCS) + Ed25519
python3 scripts/sign_certificates.py \
  --private-key ~/.config/alsi-labs/keys/alsi_cert_ed25519.pem \
  --certs results/hardware_so101/cert_s07_so101_physical_50ep.json

# 3. Create detached Ed25519 signature + RFC 3161 FreeTSA timestamp over the manifest
openssl pkeyutl -sign -inkey ~/.config/alsi-labs/keys/alsi_cert_ed25519.pem \
  -rawin -in results/hardware_so101/SO101_TRL5_ARTIFACTS.sha256 \
  -out results/hardware_so101/SO101_TRL5_ARTIFACTS.sha256.sig

openssl ts -query -data results/hardware_so101/SO101_TRL5_ARTIFACTS.sha256 \
  -no_nonce -sha256 -cert -out /tmp/so101_trl5.tsq
curl -fsS -H "Content-Type: application/timestamp-query" \
  --data-binary @/tmp/so101_trl5.tsq https://freetsa.org/tsr \
  -o results/hardware_so101/SO101_TRL5_ARTIFACTS.sha256.tsr

# 4. Cross-language public verification (Python + OpenSSL + Node.js + RFC 3161)
python3 verify_cert.py \
  --cert results/hardware_so101/cert_s07_so101_physical_50ep.json \
  --pubkey keys/alsi-signing-key.pub \
  --verify-tsr results/hardware_so101/SO101_TRL5_ARTIFACTS.sha256.tsr \
  --tsr-data results/hardware_so101/SO101_TRL5_ARTIFACTS.sha256 \
  --tsa-ca keys/freetsa_cacert.pem --tsa-cert keys/freetsa_tsa.crt
node tests/jcs_cross_lang/verify_jcs.mjs \
  --cert results/hardware_so101/cert_s07_so101_physical_50ep.json \
  --pubkey keys/alsi-signing-key.pub
```

> **Scope Reminder:** Ed25519 + RFC 8785 (JCS) + RFC 3161 signatures prove **record integrity, authorship, and timestamp** of the published physical bench dataset — they do **not** replace accredited third-party hardware/electrical safety certification (`ISO 10218` / `UL 3115`).
