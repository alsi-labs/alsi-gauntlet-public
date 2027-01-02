# SO-101 Physical Hardware Deployment & Sim-to-Real Publication Protocol (`v4.6.2` — TRL 4 -> TRL 5 Gate)

> **Strict TRL Status (`v4.6.2`):** **`TRL 4 (simulation-validated)`**. The physical `STS3215` driver (`PhysicalSO101HardwareInterface`), `obs_dim=11564` camera/state pipeline, ChArUco `<0.5 px` calibration tool, and `STS3215Watchdog` are implemented and unit-tested against MuJoCo 4.2 (`S07_SO101_VLA_MULTITASK`: `88/100 = 88.0%`, 95% Wilson CI `[80.2%, 93.0%]`, `100/100` physics-clean). **No `TRL 5+` hardware claim is made until the locked 50-episode physical campaign below is executed on our assembled dual-arm bench.**

---

## 1. Purchased Dual-Arm Bench Hardware Specification (`12V` Followers + `7.4V` Leaders)

| Subsystem | Purchased Hardware (Assembled Bench) | Electrical & Mechanical Spec | Quantity |
| :--- | :--- | :--- | :---: |
| **Follower Arms (Execution)** | WowRobo Package 3 Assembled SO-101 (Orange) | **`ST3215 C018 12V` (`1/345` gear ratio, `~2.9 N·m` peak)**, **`12V 8A` PSU** | **2× arms** (12 servos) |
| **Leader Arms (Teleop / Contingency)** | Included in 2× WowRobo Package 3 Assembled | **`STS3215 7.4V`**, **`5V 6A` PSU** (for `lerobot-record` real demos if needed) | **2× arms** (12 servos) |
| **Wrist Cameras** | Included in 2× WowRobo Package 3 | Compact UVC USB wrist cameras (`640x480 @ 30 fps MJPG`) | **2× cams** |
| **Overhead Camera & Mount** | Logitech C920x `1080p` + articulating desk clamp arm | Fixed overhead view (`z ≈ 0.45 m`, `y ≈ -0.18 m`, manual focus/exposure) | **1× cam + arm** |
| **USB & Safety Bus** | SABRENT 7-port powered USB 3.0 hub + BAOMAIN E-Stop | Latching DC emergency stop wired inline on the **12V Follower power rail** | **1× hub + 1× E-Stop** |
| **Workbench & Task Props** | 8× C-clamps + YSAGi matte black mat (`31.5×15.7"`) + 4 cm cubes | Matte non-reflective surface, 40 mm red & blue cubes, printed ChArUco board | **1× bench kit** |

> **CRITICAL ELECTRICAL WARNING — NEVER MIX POWER SUPPLIES:**
> Before plugging in ANY power adapter, apply **color-coded tape labels** to every brick and barrel plug:
> - **RED TAPE (`12V 8A`):** **FOLLOWER ARMS ONLY** (`ST3215 C018 12V 1/345`).
> - **GREEN TAPE (`5V 6A`):** **LEADER ARMS ONLY** (`7.4V` servo variant).
> Plugging a `12V` brick into a `7.4V` Leader arm immediately destroys the servo control boards. `STS3215Watchdog` enforces `10.2 V – 13.4 V` on the `12v_follower` profile by default and cuts torque immediately on any voltage fault.

---

## 2. Torque, Speed & PID Calibration (`7.4V` Simulation vs. `12V` Physical Followers)

Because `S07` simulation (`d3_so101_multitask_env.py`) trained and evaluated with `7.4V`-class torque bounds (`1.38–1.74 N·m`, nominal `1.62 N·m`, max joint velocity `3.5–4.5 rad/s`), while our physical WowRobo Followers use **`12V ST3215 C018 1/345`** servos (`~2.9 N·m` stall torque), `deploy_s07_physical.py` automatically normalizes actuator authority on the `12v_follower` profile:

| Parameter | `S07` Simulation (`7.4V` class) | Physical `12V` Follower (`ST3215 C018`) | Driver Setting (`--voltage-profile 12v_follower`) |
| :--- | :---: | :---: | :--- |
| Peak Torque | `1.38–1.74 N·m` (nom. `1.62 N·m`) | `~2.90 N·m` at `100%` | **`--torque-limit-pct 55`** (`55% × 2.90 ≈ 1.60 N·m` exact match!) |
| Voltage Watchdog | N/A | `12.0 V` nominal (`12V 8A` PSU) | **`10.2 V .. 13.4 V`** (cuts torque on brownout / E-Stop) |
| Joint Speed Limit | `3.5–4.5 rad/s` | `Goal_Speed` register (`steps/s`) | **`goal_speed=1400`** (`~2.15 rad/s` conservative ramp) + `max_step_deg=5.0°` |
| Current / Thermal Guard | N/A | `ST3215` internal telemetry | **`max_current_ma=1800 mA`**, **`max_temp_c=72°C`**, **`stall_load_pct=85%`** |
| PID (`P/I/D` EEPROM) | `kp_scale ∈ [0.82, 1.18]` | Factory `P=32, D=32, I=0` | Verify zero overshoot at `P=24–32, D=32, I=0` during 5-ep smoke test |

---

## 3. Exact Bimanual Mapping, `udev` Symlinks & Observation Contract (`obs_dim = 11564`)

- **Exact `S07` ONNX Tensor Contract (`d3_so101_vla_multitask.onnx`):**
  - `obs` (`float32[1, 11564]`):
    - `[0 : 11520]` = 3 synchronized RGB images (`top`, `wrist_left`, `wrist_right`), resized bilinear to `40×32` (`W×H`), transposed CHW (`3×32×40`), normalized `/ 255.0`.
    - `[11520 : 11556]` = `state_hist3` (`3` consecutive joint position vectors × `12` radians).
    - `[11556 : 11564]` = `lang_vec` (`8`-dim deterministic `encode_instruction()` vector).
  - `action` (`float32[1, 12]`, radians):
    - `q[0..5]` -> **Left Follower (`/dev/so101_left`)**, Servo IDs `1..6`: `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`.
    - `q[6..11]` -> **Right Follower (`/dev/so101_right`)**, Servo IDs `1..6`: `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`.
- **Deterministic Linux `udev` rules (`/etc/udev/rules.d/99-so101.rules`):**
  ```udev
  SUBSYSTEM=="tty", ATTRS{serial}=="<LEFT_USB_SERIAL>", SYMLINK+="so101_left", MODE="0666"
  SUBSYSTEM=="tty", ATTRS{serial}=="<RIGHT_USB_SERIAL>", SYMLINK+="so101_right", MODE="0666"
  ```
- **Servo ID scan / assignment utility (`deploy_s07_physical.py`):**
  ```bash
  python3 hardware/so101/deploy_s07_physical.py --scan-servos --utility-port /dev/so101_left
  python3 hardware/so101/deploy_s07_physical.py --assign-id 1:4 --utility-port /dev/ttyACM0
  ```

---

## 4. ChArUco Camera Calibration (`< 0.5 px`) & Sim Camera Matching

1. Generate and print the A4/US-Letter ChArUco board (`7×5`, `DICT_5X5_100`, `32 mm` squares):
   ```bash
   python3 hardware/so101/calibrate_charuco_so101.py --generate-board-png ./charuco_so101_7x5.png
   ```
2. Mount the overhead Logitech C920x at `z ≈ 0.45 m`, `y ≈ -0.18 m` (tilted ~`26°` toward the center green pad, `fovy ≈ 58°`) and wrist cameras matching `d3_so101_bimanual_multitask.xml` (`fovy ≈ 70°`). Disable autofocus & auto white-balance (`v4l2-ctl`).
3. Calibrate all 3 UVC cameras and verify `reprojection_error_px < 0.5` + sim-alignment recommendations:
   ```bash
   python3 hardware/so101/calibrate_charuco_so101.py \
     --cam-top /dev/video0 --cam-wrist-left /dev/video2 --cam-wrist-right /dev/video4 \
     --out-json ./so101_calibration.json
   ```
4. Execute safe torque-off `--dry-run`, then a 5-episode live smoke test:
   ```bash
   # Step A: Torque-OFF dry run (real cameras + real encoders + real ONNX CPU)
   python3 hardware/so101/deploy_s07_physical.py \
     --onnx ./d3_so101_vla_multitask.onnx --calibration-json ./so101_calibration.json \
     --dry-run --episodes 3 --out-dir ./logs_dryrun

   # Step B: 5-episode physical smoke test (12V Follower profile, 55% torque cap, 230 steps @ 30 Hz)
   python3 hardware/so101/deploy_s07_physical.py \
     --onnx ./d3_so101_vla_multitask.onnx --calibration-json ./so101_calibration.json \
     --voltage-profile 12v_follower --episodes 5 --outcome-mode operator --out-dir ./logs_smoke5
   ```

### Inter-Episode Reset & Operator Confirmation Procedure
Between consecutive episodes (`ep 1 -> 2 -> ... -> 50`), `deploy_s07_physical.py` executes the following mandatory reset protocol:
1. **Speed-Limited Return to Home (`SO101_HOME_RAD_12`):** `move_to_home_safely()` steps both Follower arms smoothly toward `SO101_HOME_RAD_12` through `STS3215Watchdog` (`max_step_deg <= 5°`, `goal_speed <= 900`, `12v_follower` torque cap) and resets the 3-frame proprioceptive history buffer.
2. **Operator Cube Reset Confirmation:** Once both arms reach `HOME`, the driver pauses and waits for the operator to place the red and blue 40 mm cubes back at the exact `(x_mm, y_mm, yaw_deg)` coordinates listed in `physical_eval_plan_50ep.json` for the next episode, then press `Enter` (or type `abort` to stop safely). In `--mock-hardware`, homing runs in memory without waiting for stdin.
3. **Reset Timing & Streaming Persistence:** Total reset duration (`reset_duration_s`) is logged per episode, and each episode record is flushed and `fsync`ed immediately to `so101_physical_episodes.jsonl` as soon as its `recorded_outcome` (`success` / `fail` / `abort`) and optional note are entered.

---

## 5. Day-1 Visual Sim-to-Real Contingency Plan (Using Our 2 Included Leader Arms)

If zero-shot visual transfer underperforms on Day 1 due to real-world lighting, reflections, or camera FOV mismatch (expected risk when bridging MuJoCo RGB to real UVC webcams):

1. **Zero-GPU Fast Capture with Our 2 Assembled Leaders (`~25 min` for 30–50 real demos):**
   Plug both `7.4V` Leader arms into their **GREEN `5V 6A`** supplies (`/dev/so101_leader_left`, `/dev/so101_leader_right`) and record 30–50 clean tabletop demonstrations directly on our physical bench using `lerobot-record`:
   ```bash
   lerobot-record \
     --robot.type=bi_so101_follower \
     --robot.left_arm_port=/dev/so101_left \
     --robot.right_arm_port=/dev/so101_right \
     --teleop.type=bi_so101_leader \
     --teleop.left_arm_port=/dev/so101_leader_left \
     --teleop.right_arm_port=/dev/so101_leader_right \
     --robot.cameras='{top: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, wrist_left: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30}, wrist_right: {type: opencv, index_or_path: 4, width: 640, height: 480, fps: 30}}' \
     --dataset.repo_id=alsi-labs/so101-physical-bench-demos \
     --dataset.num_episodes=45 \
     --dataset.single_task="Pick up the red cube with the right arm and place it on the green center zone."
   ```
2. **Co-Training / Visual Domain Randomization Plan (ONLY after founder approval — `$0` cloud spend until triggered):**
   - Mix 45 real tabletop demos with `S07` simulated demos under aggressive visual DR (hue/brightness/contrast jitter, random table background textures, shadow polygons, UVC MJPG compression artifacts, camera pose jitter `±3 cm / ±5°`), export a new frozen `.onnx`, and re-run the exact same pre-registered 50-episode bench protocol disclosing both zero-shot (`v1`) and fine-tuned (`v2`) rates honestly.

---

## 6. Standardized 50-Episode Pre-Registered Study, Uncut Video & Cryptographic Sealing

1. **Pre-Register Plan BEFORE Episode 1 (SHA-256 + RFC 3161):**
   ```bash
   python3 hardware/so101/generate_eval_plan_50ep.py --seed 20270108 --episodes 50 --out physical_eval_plan_50ep.json
   sha256sum physical_eval_plan_50ep.json
   openssl ts -query -data physical_eval_plan_50ep.json -no_nonce -sha256 -cert -out /tmp/plan.tsq
   curl -fsS -H "Content-Type: application/timestamp-query" --data-binary @/tmp/plan.tsq \
     https://freetsa.org/tsr -o physical_eval_plan_50ep.json.tsr
   ```
2. **Locked Pre-Registered 50-Episode Operator Execution (`--steps-per-ep 230`, `30 Hz`, `--outcome-mode operator`):**
   ```bash
   PLAN_SHA=$(sha256sum physical_eval_plan_50ep.json | awk '{print $1}')
   python3 hardware/so101/deploy_s07_physical.py \
     --onnx ./d3_so101_vla_multitask.onnx \
     --calibration-json ./so101_calibration.json \
     --eval-plan ./physical_eval_plan_50ep.json \
     --eval-plan-sha256 "$PLAN_SHA" \
     --episodes 50 \
     --outcome-mode operator \
     --out-dir ./logs_trl5_50ep
   ```
   The driver refuses to connect if `--eval-plan-sha256` mismatches or if `--episodes` exceeds the plan, logs every episode immediately to `so101_physical_episodes.jsonl` with a forward SHA-256 chain (`prev_record_sha256` / `record_sha256`), prints `chain_head_sha256` and `record_count` to stdout on session open (`session_opened`, right after writing `session_header`), after every `episode` record (`episode_chain_head`), and on session close (`session_closed`, saving them in `so101_physical_run_log.json` and `chain_anchor.json`), and computes final success rate + Wilson 95% CI with aborted/unexecuted planned episodes included in the denominator.
   - **External Chain Anchor (On Session Open & On Session Close) + RFC 3161 Timestamp Before Any `--resume` (Mandatory):**
     1. **At session open (`session_opened`):** Immediately after `hw.connect()` writes `session_header` and before executing the first episode (or the first resumed episode), the operator MUST publish `session_id`, `chain_head_sha256`, and `record_count` in a comment on the active audit issue (`alsi-labs/audit-inbox#3`). Publishing at session open prevents an aborted/crashed subsequent session from being erased by rolling the JSONL back to the previous session's closing anchor; the final auditor verifies that every published `session_id` appears in `so101_physical_episodes.jsonl`.
     2. **At session close (`session_closed`):** Whenever a physical session closes (complete, operator-aborted, E-Stopped, or interrupted), the operator MUST publish the final `chain_head_sha256`, `record_count`, and `session_id` in a comment on the active audit issue (`alsi-labs/audit-inbox#3`) **before** running any `--resume`. That external comment anchors the log against tail truncation and full-chain rewrites. Immediately stamp an RFC 3161 timestamp of `chain_anchor.json` using the locks pipeline and verify it offline:
     ```bash
     openssl ts -query -data ./logs_trl5_50ep/chain_anchor.json -no_nonce -sha256 -cert -out /tmp/chain_anchor.tsq
     curl -fsS -H "Content-Type: application/timestamp-query" --data-binary @/tmp/chain_anchor.tsq \
       https://freetsa.org/tsr -o ./logs_trl5_50ep/chain_anchor.json.tsr
     python3 verify_cert.py --verify-tsr ./logs_trl5_50ep/chain_anchor.json ./logs_trl5_50ep/chain_anchor.json.tsr
     ```
     Include the RFC 3161 verification output (and `sha256sum ./logs_trl5_50ep/chain_anchor.json.tsr`) in the same GitHub audit comment. When resuming an interrupted session, `--resume` enforces both `--expected-chain-head` and `--expected-record-count` matching the published anchor before `connect()`:
     ```bash
     python3 hardware/so101/deploy_s07_physical.py \
       --onnx ./d3_so101_vla_multitask.onnx \
       --calibration-json ./so101_calibration.json \
       --eval-plan ./physical_eval_plan_50ep.json \
       --eval-plan-sha256 "$PLAN_SHA" \
       --episodes 50 \
       --outcome-mode operator \
       --out-dir ./logs_trl5_50ep \
       --resume \
       --expected-chain-head "$PUBLISHED_CHAIN_HEAD" \
       --expected-record-count "$PUBLISHED_RECORD_COUNT"
     ```
3. **Strict Task & Lighting Split:** `17 T0` (handover red R->L) + `17 T1` (handover blue L->R) + `16 T2` (place red on green center); `25` studio-lighting + `25` side-lighting. Never discard failed trials.
4. **Binary Pass Criterion & Mandatory Failure Taxonomy (`F1..F6`):**
   - Pass: clean grasp & transfer/placement (`<= 30 mm` from goal, `>= 1.0 s` stationary), distractor moved `<= 20 mm`, `0` E-stops/overloads, loop `>= 20 Hz` & ONNX `< 5 ms`.
   - Failure codes: `F1_GRASP_MISS`, `F2_IN_TRANSIT_SLIP`, `F3_DISTRACTOR_CONTACT`, `F4_LATENCY_OR_OSCILLATION`, `F5_CAMERA_LIGHTING_SHIFT`, `F6_HARDWARE_FAULT_OR_ESTOP`.
5. **Uncut `1920x1080 @ 30 fps` Video & `RFC 8785 JCS + Ed25519 + RFC 3161` Signing:**
   - Record continuous single-take H.264 MP4 framing both arms, operator E-Stop hand, and visible UTC clock; show `sha256sum` pre-roll slate for `.onnx` and `physical_eval_plan_50ep.json`.
   - Seal final artifacts (`SO101_TRL5_ARTIFACTS.sha256`, `.sig`, `.tsr`, `cert_s07_so101_physical_50ep.json` with `scripts/sign_certificates.py`, verified cross-language with `verify_cert.py --verify-tsr` and `node tests/jcs_cross_lang/verify_jcs.mjs`).
   - *Scope Reminder:* Signatures prove record integrity, authorship, and timestamp only — never third-party electrical/hardware safety certification.
