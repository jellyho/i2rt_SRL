"""Remote camera protocol tests without a physical RealSense device."""
from __future__ import annotations

import socket
import struct
import threading
import time

import numpy as np
import pytest

from workstation.lerobot_recorder.config import CameraSpec, RecorderConfig, apply_camera_transport
from workstation.lerobot_recorder.cameras import make_camera_manager
from workstation.lerobot_recorder.remote_camera_server import CameraTCPServer
from workstation.lerobot_recorder.remote_cameras import RemoteCameraManager, probe_remote, read_packet


class FakeCameraManager:
    def __init__(self, cfg):
        self.specs = cfg.cameras
        self.images = {
            spec.key: np.arange(spec.width * spec.height * 3, dtype=np.uint8).reshape(spec.height, spec.width, 3)
            for spec in cfg.cameras
        }
        self._stamps = {spec.key: 111.0 + index for index, spec in enumerate(cfg.cameras)}
        self.good = True

    def read(self):
        return {k: value.copy() for k, value in self.images.items()}

    def stamps(self):
        return dict(self._stamps)

    @property
    def healthy(self):
        return self.good

    def health_by_key(self):
        return {key: self.good for key in self.images}

    def intrinsics(self, key):
        return {"fx": 1.5, "fy": 1.5, "cx": 4.0, "cy": 3.0, "width": 9, "height": 6}


def _config():
    return RecorderConfig(cameras=[CameraSpec("agentview", "S0", width=9, height=6, fps=30),
                                   CameraSpec("wrist_left", "S1", width=9, height=6, fps=30)])


def _until(test, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if test():
            return True
        time.sleep(0.02)
    return False


def test_config_keeps_local_by_default():
    cfg = _config()
    apply_camera_transport(cfg, {})
    assert cfg.camera_backend == "local"
    assert make_camera_manager(cfg).__class__.__name__ == "CameraManager"
    apply_camera_transport(cfg, {"camera_transport": {"backend": "remote", "host": "192.168.77.2", "port": 11555}})
    assert cfg.camera_backend == "remote"
    assert isinstance(make_camera_manager(cfg), RemoteCameraManager)
    with pytest.raises(ValueError):
        apply_camera_transport(cfg, {"camera_transport": {"backend": "invalid"}})


def test_stream_preserves_rgb_frames_and_rejects_stale():
    cfg = _config()
    fake = FakeCameraManager(cfg)
    with CameraTCPServer(("127.0.0.1", 0), fake, fps=20.0) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        cfg.camera_host = "127.0.0.1"
        cfg.camera_port = server.server_address[1]
        cfg.camera_backend = "remote"
        assert probe_remote(cfg)["found"] == 2
        receiver = RemoteCameraManager(cfg)
        try:
            receiver.start()
            assert _until(lambda: receiver.healthy), "remote camera link never became healthy"
            for key in receiver.image_keys:
                assert np.array_equal(receiver.read()[key], fake.images[key])
                assert receiver.shape_of(key) == (6, 9, 3)
                assert receiver.intrinsics(key)["fx"] == 1.5
            before = receiver.stamps()
            time.sleep(0.15)
            assert receiver.stamps() == before, "replayed frame must not refresh its capture stamp"
            fake._stamps["agentview"] = 200.0
            assert _until(lambda: receiver.stamps()["agentview"] != before["agentview"])
            assert receiver.stamps()["wrist_left"] == before["wrist_left"]
            fake.good = False
            assert _until(lambda: not receiver.healthy)
        finally:
            receiver.stop()
            server.shutdown()
            thread.join(timeout=1)


def test_protocol_rejects_wrong_shape():
    spec = CameraSpec("agentview", "S", width=9, height=6)
    left, right = socket.socketpair()
    try:
        data = b'{"version":1,"cameras":[{"key":"agentview","serial":"S","shape":[99,9,3],"nbytes":2673}]}'
        left.sendall(struct.pack("!I", len(data)) + data)
        with pytest.raises(ValueError, match="unexpected remote shape"):
            read_packet(right, [spec])
    finally:
        left.close()
        right.close()


def test_agentview_only_client_can_use_all_camera_server():
    cfg = _config()  # server sends agentview + wrist_left
    fake = FakeCameraManager(cfg)
    with CameraTCPServer(("127.0.0.1", 0), fake, fps=20) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        client_cfg = RecorderConfig(cameras=[cfg.cameras[0]], camera_backend="remote",
                                    camera_host="127.0.0.1", camera_port=server.server_address[1])
        receiver = RemoteCameraManager(client_cfg)
        try:
            assert probe_remote(client_cfg)["found"] == 1
            receiver.start()
            assert _until(lambda: receiver.healthy)
            assert list(receiver.read()) == ["agentview"]
            assert np.array_equal(receiver.read()["agentview"], fake.images["agentview"])
        finally:
            receiver.stop()
            server.shutdown()
            thread.join(timeout=1)


def test_probe_reports_single_failed_camera_not_all_missing():
    cfg = _config()
    fake = FakeCameraManager(cfg)
    def partial():
        return {"agentview": True, "wrist_left": False}
    fake.health_by_key = partial
    with CameraTCPServer(("127.0.0.1", 0), fake, fps=20.0) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        cfg.camera_host = "127.0.0.1"
        cfg.camera_port = server.server_address[1]
        try:
            result = probe_remote(cfg)
            assert result == {"found": 1, "total": 2, "missing": ["wrist_left"]}
        finally:
            server.shutdown()
            thread.join(timeout=1)
