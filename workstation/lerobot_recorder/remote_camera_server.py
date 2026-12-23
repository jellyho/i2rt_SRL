"""NUC-side camera streaming service, standalone from the robot control server.

Run on the NUC after installing pyrealsense2 into its existing robot .venv::
    .venv/bin/python -m workstation.lerobot_recorder.remote_camera_server \\
        --host 192.168.77.2 --port 11555

The source is exactly the existing RealSense CameraManager (same serials, FPS,
exposure, reconnection and intrinsics). Frames are RGB8 raw over 2.5GbE, so
recorded images are not modified by a lossy network video encoder.
"""
from __future__ import annotations

import argparse
import json
import logging
import socketserver
import struct
import threading
import time

from i2rt.serving.rig_config import apply_camera_serials, load_rig
from workstation.lerobot_recorder.cameras import CameraManager
from workstation.lerobot_recorder.config import RecorderConfig, default_cameras

logger = logging.getLogger(__name__)


class _Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        manager: CameraManager = self.server.manager  # type: ignore[attr-defined]
        period = 1.0 / self.server.fps  # type: ignore[attr-defined]
        while not self.server.stopping.is_set():  # type: ignore[attr-defined]
            start = time.monotonic()
            frames = manager.read()
            stamps = manager.stamps()
            healthy = manager.healthy
            health_by_key = manager.health_by_key()
            descriptors = []
            payloads = []
            for spec in manager.specs:
                img = frames[spec.key]
                descriptors.append({
                    "key": spec.key,
                    "serial": spec.serial,
                    "shape": list(img.shape),
                    "nbytes": int(img.nbytes),
                    "stamp": stamps.get(spec.key),
                    "healthy": health_by_key.get(spec.key, False),
                    "intrinsics": manager.intrinsics(spec.key),
                })
                payloads.append(img.tobytes(order="C"))
            head = json.dumps({"version": 1, "healthy": healthy, "cameras": descriptors}, separators=(",", ":")).encode("utf-8")
            try:
                self.request.sendall(struct.pack("!I", len(head)) + head)
                for payload in payloads:
                    self.request.sendall(payload)
            except (BrokenPipeError, ConnectionResetError, OSError):
                break
            self.server.stopping.wait(max(0.0, period - (time.monotonic() - start)))  # type: ignore[attr-defined]


class CameraTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, manager: CameraManager, fps: float = 30.0):
        super().__init__(address, _Handler)
        self.manager = manager
        self.fps = max(float(fps), 1.0)
        self.stopping = threading.Event()

    def server_close(self) -> None:
        self.stopping.set()
        super().server_close()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="NUC YAM raw RGB camera stream server")
    p.add_argument("--config", default=None, help="rig YAML; defaults to the repository config.yaml")
    p.add_argument("--host", default="192.168.77.2", help="bind only to the NUC wired LAN address")
    p.add_argument("--port", type=int, default=11555)
    p.add_argument("--fps", type=float, default=30.0, help="network send rate; cameras keep their own cfg fps")
    args = p.parse_args(argv)
    rig = load_rig(args.config)
    cfg = RecorderConfig(cameras=apply_camera_serials(default_cameras(), rig))
    manager = CameraManager(cfg)
    manager.start()
    logger.info("camera roles: %s", [(s.key, s.serial, s.width, s.height, s.fps) for s in cfg.cameras])
    try:
        with CameraTCPServer((args.host, args.port), manager, args.fps) as server:
            logger.info("camera stream listening on %s:%d (RAW RGB8)", args.host, args.port)
            server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        manager.stop()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    main()
