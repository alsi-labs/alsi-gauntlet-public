# ALSI APEX `v4.6.3` — Physical SO-101 Hardware Driver, `RobotAdapterSpec` & Plug-and-Play PR CI

**Release Tag:** `v4.6.3`  
**Maturity Scope:** `TRL 4 (simulation-validated)` — software bridge ready ahead of physical bimanual `SO-101` bench validation (`TRL 4 -> TRL 5`, Q1 2027).  
**Cryptographic Seal:** `RELEASE_MANIFEST_v4.6.3.sha256` signed with official Ed25519 key `alsi-ed25519-17ca6f57b5eb0123` (`https://alsilabs.com/.well-known/alsi-signing-key.pub`) and timestamped via FreeTSA RFC 3161 (`.tsr`).

---

## Highlights

1. **Physical Bimanual SO-101 Hardware Driver (`hardware/so101/`):**
   - Full `PhysicalSO101HardwareInterface`, `FeetechSTS3215ArmBus` (`scservo_sdk` protocol 0, IDs `1..6`, `--scan-servos`, `--assign-id`), `TriCameraUVCManager` (3 synchronized OpenCV UVC cameras), and `STS3215Watchdog` (`12v_follower` default `10.2–13.4 V`, `55%` torque limit `≈ 1.60 N·m`, `1800 mA`, `72 °C`, stall/timeout/E-Stop torque cut, `--dry-run`, `--episodes 5`).
   - Unified `obs_dim = 11564` across code, docstring, and unit tests (`tests/test_so101_physical_driver.py`).
   - Updated `SO101_PHYSICAL_PROTOCOL.md` (`12V 8A` Followers vs. `7.4V / 5V 6A` Leaders + `lerobot-record` Day-1 contingency), `calibrate_charuco_so101.py` (`< 0.5 px`), and deterministic 50-episode pre-registration generator `generate_eval_plan_50ep.py`.

2. **`RobotAdapterSpec` Customer Integration Contract (`adapters/`):**
   - YAML schema + Python base class (`adapters/robot_adapter_spec.schema.yaml`, `adapters/base_adapter.py`) supporting `ONNX`, `TorchScript`, and `HTTP/VLA` inference clients with automated privileged-observation and license gates.
   - Two end-to-end tested reference examples (`tests/test_robot_adapter_spec.py`):
     - **MuJoCo Menagerie UR10e:** `adapters/examples/mujoco_menagerie_ur10e/` (verified live in MuJoCo 4.2 physics).
     - **ROS 2 + HTTP VLA Server:** `adapters/examples/ros2_bimanual_bridge/` (verified live against local HTTP VLA inference).

3. **5-Minute Plug-and-Play Pull Request Action (`.github/actions/alsi-certify/`):**
   - Upgraded `alsi-certify` GitHub Action to cover all 15 suites (`S01–S03`, `S05–S16`) with `--compare-published` and rich Markdown `$GITHUB_STEP_SUMMARY` reports, documented in `docs/GITHUB_ACTION_QUICKSTART.md`.

4. **Unchanged Benchmark Integrity:**
   - Zero historical evaluation seeds, physics tolerances, ONNX hashes, or certificate scores were altered. All `40/40` RFC 8785 (JCS) + Ed25519 certificates remain valid across Python, Node.js, and Go.

---

## Independent Verification Commands

```bash
# 1. Verify all manifest file hashes
sha256sum -c keys/RELEASE_MANIFEST_v4.6.3.sha256

# 2. Verify Ed25519 signature + RFC 3161 timestamp + all 40/40 JCS certificates
python3 verify_cert.py --all
openssl pkeyutl -verify -pubin -inkey keys/alsi-signing-key.pub \
  -rawin -in keys/RELEASE_MANIFEST_v4.6.3.sha256 \
  -sigfile keys/RELEASE_MANIFEST_v4.6.3.sha256.sig
openssl ts -verify -data keys/RELEASE_MANIFEST_v4.6.3.sha256 \
  -in keys/RELEASE_MANIFEST_v4.6.3.sha256.tsr \
  -CAfile keys/freetsa_cacert.pem -untrusted keys/freetsa_tsa.crt

# 3. Run full test suite
python3 -m unittest discover -s tests -v
```
