# NUC-hosted RealSense cameras (opt-in)

This is an opt-in **lossless RGB8 camera transport** added to the existing
`i2rt_SRL` code. The existing local camera path is the default, and the
Workstation Recorder GUI, frame keys, LeRobot writer, and robot portal client
are unchanged.

## Hardware and environments

- NUC: YAM arms/CAN and three RealSense cameras, connected by `192.168.77.2`.
- Workstation: GUI, training and datasets, connected by `192.168.77.1`.
- Camera stream: NUC TCP `11555`, **raw RGB8 (no JPEG loss)**, read-only.
- Robot state/control: unchanged portal TCP `11331`.
- At 640×480 RGB, 3 cameras × 30 fps = 82,944,000 image bytes/sec before
  protocol overhead (about 0.66 Gb/s), so prefer the direct 2.5 GbE cable.
- The receiver is nonblocking for the Recorder loop. Source capture timestamps
  are used as change identifiers; client-side `stamps()` report receive-time
  freshness, **not synchronized NUC-to-Workstation acquisition timestamps**.

## 1. Verify camera serials BEFORE starting

The D455 was replaced. Check whether its serial changed, and which D405 is
physically left/right. On NUC, after `pyrealsense2` is available, run:

```bash
cd ~/i2rt_SRL
.venv/bin/python - <<'PY'
import pyrealsense2 as rs
for device in rs.context().query_devices():
    print(device.get_info(rs.camera_info.name), device.get_info(rs.camera_info.serial_number))
PY
```

Set `cameras.agentview.serial` (and wrist mapping if needed) in the **NUC and
Workstation's separately modified** `config.yaml` files. The receiver refuses a
serial mismatch, to avoid recording an unexpected physical camera under a
familiar dataset role. Confirm physical orientation rather
than relying only on matching serial strings. Recheck lighting/exposure after
moving labs. The old `cameras.agentview.extrinsic` calibration is invalid if
camera placement or physical camera changed; recalibrate before using geometry
or overlay-dependent features.

## 2. Install the single missing package on NUC

Your existing NUC `.venv` is Python 3.12.3. The wheel for
`pyrealsense2==2.59.1.11053` is published for Linux x86_64 CPython 3.12.

```bash
cd ~/i2rt_SRL
uv pip install --python .venv/bin/python 'pyrealsense2==2.59.1.11053'
.venv/bin/python -c 'import pyrealsense2 as rs; print(rs.__version__ if hasattr(rs,"__version__") else "RealSense import OK")'
```

This does **not** create another environment or run setup scripts. Add the
explicit dependency to a project extra before publishing a production setup.
If device access fails despite USB enumeration, inspect RealSense udev rules
and permissions; don't blindly reinstall the entire environment.

## 3. Start NUC camera service (independently of the robot service)

```bash
cd ~/i2rt_SRL
.venv/bin/python -m workstation.lerobot_recorder.remote_camera_server \
  --host 192.168.77.2 --port 11555 --fps 30
```

Keep this terminal running during the test. On the Workstation, in another
terminal, confirm the port is reachable with:

```bash
python3 - <<'PY'
import socket
with socket.create_connection(('192.168.77.2', 11555), timeout=2):
    print('NUC camera TCP reachable')
PY
```

The camera socket binds by default to the NUC's isolated cable IP, NOT all
interfaces. Do not expose the camera port to untrusted networks; this proof of
concept uses no authentication or encryption.

## 4. Choose remote cameras on Workstation (NUC needs no transport entry)

In the Workstation's existing `config.yaml`, add at top level:

```yaml
camera_transport:
  backend: remote
  host: 192.168.77.2
  port: 11555
```

Keep `cameras:`, `robot:`, and `recorder:` sections intact. `robot.host`
remains `192.168.77.2` and `robot.port` remains `11331`; do not confuse the
two TCP ports. The settings also apply to `yam-data deploy` and `yam-data
calibrate` because they share the camera factory. If you want a separate
config file instead, pass `--config /path/to/file.yaml` to each workstation
command; it must include the other original YAML sections, too.

## 5. Verify the receiver WITHOUT moving the robot

From workstation `snu2`:

```bash
cd ~/i2rt_SRL
~/miniforge3/envs/yam_ws/bin/python - <<'PY'
from i2rt.serving.rig_config import load_rig, apply_camera_serials
from workstation.lerobot_recorder.config import RecorderConfig, default_cameras, apply_camera_transport
from workstation.lerobot_recorder.cameras import make_camera_manager, detect_cameras
import time
rig = load_rig(None)
cfg = apply_camera_transport(RecorderConfig(cameras=apply_camera_serials(default_cameras(), rig)), rig)
print('presence:', detect_cameras(cfg))
cam = make_camera_manager(cfg)
cam.start()
try:
    for _ in range(6):
        time.sleep(1)
        print('healthy=', cam.healthy, 'ages=', cam.age_s(),
              'shapes=', {k:v.shape for k,v in cam.read().items()})
finally:
    cam.stop()
PY
```

## 6. Run the GUI after a separate robot server is verified

With cameras healthy, and only after the robot's physical safety/teleop checks:

NUC robot terminal:

```bash
cd ~/i2rt_SRL
robot/yam teleop
```

Workstation desktop session:

```bash
cd ~/i2rt_SRL
workstation/yam-data record
```

The GUI still records to the workstation's `recorder.root`. `yam-data
record --mock` remains a fully local synthetic end-to-end GUI check.

## Scope and limitations

- NUC `pyrealsense2` wheel and udev permissions are not verified by offline tests.
- Local camera tuner (`yam-data tune`) uses `pyrealsense2` directly and does
  **not** remotely tune NUC camera options; edit NUC YAML and restart the
  camera service for now. `yam-data cams` on the workstation reports remote
  role/serial presence; the GUI setup status probes the same NUC server.
- Raw frame streaming is lossless but uses more network bandwidth than JPEG.
- Sender timestamps are deliberately not compared to workstation's monotonic
  clock. Do time synchronization/synchrony validation before latency-critical
  closed-loop policy evaluation.
- The stream is a preview/record input, not an authenticated remote API.
- Robot safety, motor movement, calibration and actual 3-camera hardware tests
  have NOT been executed by these unit tests.
