# SNU YAM rig: SNU2 workstation + NUC (arms and cameras)

This setup records bimanual YAM teleoperation demonstrations as LeRobot datasets. It differs
from upstream ([jellyho/i2rt_SRL](https://github.com/jellyho/i2rt_SRL) @ `7c0ad11`) in one
way: **the three RealSense cameras are plugged into the NUC**, next to the arms, instead of
into the workstation. The workstation gets camera frames over the network. Robot and camera
models, the robot server, the recorder GUI, and the dataset format are unchanged.

## Architecture

```
               direct wired link (2.5GbE), example addresses
 ┌──────────────────────── NUC 192.168.77.2 ────────────────────────┐
 │                                                                   │
 │  CAN ── 2× YAM follower + 2× YAM leader (teaching handles)        │
 │     robot/yam teleop  → i2rt.serving robot server ── TCP :11331 ──┼──┐  portal: state, leader,
 │                                                                   │  │  buttons, applied action
 │  USB3 ── D455 agentview, D405 wrist_left, D405 wrist_right        │  │
 │     robot/yam camera  → remote_camera_server     ── TCP :11555 ──┼──┤  raw RGB8 frames + header
 │                         (CameraManager: 1 thread/camera,          │  │  (serial, shape, stamp,
 │                          reconnect, locked exposure)              │  │   health, intrinsics)
 └───────────────────────────────────────────────────────────────────┘  │
 ┌──────────────────── SNU2 workstation 192.168.77.1 ───────────────┐  │
 │  workstation/yam-data record                                      │◀─┘
 │    PortalBridge (polls robot)  +  RemoteCameraManager (receives)  │
 │    → EpisodeGate (IDLE→ENGAGED→HOMING→IDLE = one episode)         │
 │    → AsyncDatasetWriter → LeRobotDataset at recorder.root         │
 └───────────────────────────────────────────────────────────────────┘
```

- **Robot link (`:11331`)**: upstream's portal protocol, unchanged. The workstation polls robot
  snapshots at 2× the recorder rate.
- **Camera link (`:11555`)**: new in this setup. For each packet: a 4-byte length, a JSON header,
  then raw `uint8` RGB arrays. There's no lossy codec. Three 640×480 streams at 30 fps come to
  about 0.66 Gb/s, so use the direct 2.5GbE cable. The link has **no authentication or
  encryption**, so keep it on an isolated cable or VLAN.
- **Which side owns what:** capture, reconnection, and camera options run on the NUC. The
  workstation never touches USB cameras in this mode.

## The three cameras

| Role (dataset key) | Model | Mounted | Stream |
|---|---|---|---|
| `agentview` | RealSense **D455** | third-person, facing the workspace | color rgb8 640×480 @ 30 |
| `wrist_left` | RealSense **D405** | left follower wrist | color rgb8 640×480 @ 30 |
| `wrist_right` | RealSense **D405** | right follower wrist | color rgb8 640×480 @ 30 |

Images land in the dataset as `observation.images.<role>`.

- **The D455 has been replaced** since upstream's configuration. Upstream's serials, exposure
  values, and `agentview` extrinsic don't apply to our rig. Recalibrate (`yam-data calibrate`)
  before using anything that depends on geometry.
- **Roles come from serials.** If a serial is missing, the camera server assigns devices in
  sorted order, which can silently swap roles. Always pin all three serials, and confirm left
  and right physically.
- **Connect at USB 3.** At USB 2 a camera starves ("stopped delivering frames").

## Setup

### 0 · One-time

**NUC** (robot and cameras):
```bash
git clone <this repo> ~/i2rt_SRL && cd ~/i2rt_SRL
robot/setup_robot_env.sh                         # uv venv at .venv + i2rt
uv pip install --python .venv/bin/python 'pyrealsense2==2.59.1.11053'   # the version our NUC runs
robot/yam can                                     # persistent CAN names (see docs/guides/set-persistent-can-ids.md)
```
The cameras are now on the NUC, so the NUC user needs USB access to them. Either install
librealsense's `99-realsense-libusb.rules` (`workstation/setup_workstation_env.sh` shows how), or
use the two-line rule our NUC runs, for the D405 (`0b5b`) and D455 (`0b5c`):
```bash
sudo tee /etc/udev/rules.d/99-yam1-realsense.rules >/dev/null <<'EOF'
SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", ATTR{idVendor}=="8086", ATTR{idProduct}=="0b5b", MODE:="0660", GROUP:="plugdev"
SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", ATTR{idVendor}=="8086", ATTR{idProduct}=="0b5c", MODE:="0660", GROUP:="plugdev"
EOF
sudo udevadm control --reload && sudo udevadm trigger
sudo usermod -aG plugdev "$USER"     # log out and back in
```

**Direct cable (both machines)**: give the 2.5GbE ports static addresses on their own subnet.
With NetworkManager (replace `<ifname>` with the port the cable is in; `ip link` lists them):
```bash
# NUC
sudo nmcli con add type ethernet ifname <ifname> con-name yam-link ipv4.method manual ipv4.addresses 192.168.77.2/24 ipv6.method disabled
# workstation
sudo nmcli con add type ethernet ifname <ifname> con-name yam-link ipv4.method manual ipv4.addresses 192.168.77.1/24 ipv6.method disabled
ping -c3 192.168.77.2                # from the workstation
```
No gateway on this link, so each machine keeps its normal internet route. If you use other
addresses, change `robot.host` and `camera_transport.host` in `config.yaml`, and pass
`--host` to `robot/yam camera` (its default is `192.168.77.2`).

**Workstation**:
```bash
git clone <this repo> ~/i2rt_SRL && cd ~/i2rt_SRL
workstation/setup_workstation_env.sh              # conda env `yam_ws` (lerobot, PyQt, ...)
```

### 1 · Config (both machines, same file)

```bash
cp config/examples/snu_nuc_cameras.example.yaml config.yaml
git update-index --skip-worktree config.yaml      # your real serials never get committed
```
Fill in every `SET_ME` and adjust the addresses if yours differ. Machine-specific values
(serials, exposure, extrinsics, dataset names) belong only in each machine's local
`config.yaml`. **Don't commit them.** To bring in an upstream change to `config.yaml` later, run
`git update-index --no-skip-worktree config.yaml` first and merge by hand.

**Camera serials.** On the NUC, with no other camera process running:
```bash
.venv/bin/python - <<'PY'
import pyrealsense2 as rs
for d in rs.context().query_devices():
    print(d.get_info(rs.camera_info.name), d.get_info(rs.camera_info.serial_number))
PY
```

### 2 · Launch

| Terminal | Machine | Command |
|---|---|---|
| 1 | NUC | `robot/yam canup` (once per boot), then `robot/yam camera` |
| 2 | NUC | `robot/yam teleop` |
| 3 | workstation | `workstation/yam-data cams` (expect all three `OK`), then `workstation/yam-data record` |

The other modes swap terminals 2 and 3; the camera server (terminal 1) stays the same:

| Mode | NUC (terminal 2) | Workstation (terminal 3) |
|---|---|---|
| Record demonstrations | `robot/yam teleop` | `workstation/yam-data record` |
| Deploy / evaluate a policy | `robot/yam deploy` | `workstation/yam-data deploy` (policy server as in the upstream README) |
| Replay a recorded dataset | `robot/yam deploy` | `workstation/yam-data deploy`, set mode = `dataset` and pick an episode |
| Camera calibration | `robot/yam teleop` | `workstation/yam-data calibrate` |
| Check cameras only | none | `workstation/yam-data cams` |

- `robot/yam camera` currently binds `192.168.77.2:11555` at 30 fps (hardcoded in the
  launcher). If your address differs, pass `--host <nuc-ip>`; later flags override.
- Start the camera server and robot server independently. Either one can be restarted while the
  workstation GUI stays open, and the workstation reconnects on its own.
- `yam-data deploy` and `yam-data calibrate` use the same remote cameras. `yam-data tune`
  refuses a remote backend. Tune on the NUC with a local-backend config, then copy the values
  across.

### 3 · Recording

Lift both leaders to engage, which starts an episode. Lower them to release; the arms go home,
and the episode ends when they're back at IDLE. Leader buttons (upper = 0, lower = 1):

| Button | Effect |
|---|---|
| left lower (`left.1`) | success, then home, then save |
| right lower (`right.1`) | fail, then home, then save |
| right upper (`right.0`) | **discard**, then home. The episode isn't written. |
| left upper (`left.0`) | fine-grained (scaled) control toggle |

## Verify before recording real data

1. On the NUC: `robot/yam camera` logs three roles with the expected serials.
2. On the workstation: `workstation/yam-data cams` shows `OK` for `agentview`, `wrist_left`, and
   `wrist_right`.
3. Cover each lens by hand and check that the matching GUI tile goes dark.
4. Run a dry episode with `robot/yam teleop --sim` before using the real arms.
5. Record one episode with each button and confirm the dataset gains episodes only for
   success and fail: `workstation/yam-data check-videos`.

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `cams` shows all three missing | Camera server not running, wrong `camera_transport.host`, server bound to another interface, or a firewall on `:11555`. Check with `nc -vz 192.168.77.2 11555`. |
| "NUC serial does not match workstation configuration" | The two machines' `config.yaml` files differ. Use the same file on both. |
| "unexpected remote shape" | `width`/`height` differ between the NUC and workstation configs. |
| One camera missing or flickering | USB 2 link or cable. On the NUC, check speed: `for d in /sys/bus/usb/devices/*/; do [ "$(cat $d/idVendor 2>/dev/null)" = 8086 ] && echo "$(basename $d) $(cat $d/speed)"; done` (needs `5000`). Also check the udev rules. |
| Stuttering video / large "worst image age" log lines | Check link speed (`ethtool <iface>`, `iperf3`). Make sure no second viewer is streaming from `:11555`. |
| Recorder refuses to start: wrong robot mode | Restart the NUC robot server with the mode the tool asks for (`robot/yam teleop` vs `robot/yam deploy`). |
| "frame queue filled" at episode start | The video encoder is starting up. This is expected briefly; if it persists, the encoder can't keep up. |

## Known limitations (audited, not yet fixed)

These are documented so that recordings can be judged correctly. Fixes are planned as
separate, reviewable commits.

- **No capture timestamps in the dataset.** LeRobot stores `frame_index / fps`. NUC frame stamps
  only detect new frames; the two clocks aren't synchronized. Images reach the workstation
  roughly 10–45 ms later than with local USB (estimated, **not yet measured**).
- **Staleness thresholds differ.** A remote camera counts as unhealthy after 2 s with no new
  frame; a local one after about 1 s. Up to around 1–2 s of frozen frames can be recorded
  before recording pauses.
- **Teleop skips aren't counted.** While a camera is unhealthy, teleop ticks are dropped without
  a counter, so the episode timeline compresses through the gap.
- **The discard button isn't latched** (upstream behaviour). A very short tap on `right.0` can
  send the arms home without the recorder seeing the press, and the episode is then saved
  unlabeled. Press deliberately, and check the episode count.
- **Hardcoded addresses.** The camera launcher and server defaults assume `192.168.77.2:11555`.

## Status

| Item | Status |
|---|---|
| NUC camera server + workstation receiver | the working SNU rig setup, unchanged since 2026-11-21 |
| Offline protocol tests (`tests/test_remote_cameras.py`) | present; 5 passed (2026-12-18) |
| Hardware acceptance (fault injection, video/action lag, discard taps) | **not yet run** |
