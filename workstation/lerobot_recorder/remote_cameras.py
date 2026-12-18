"""Lossless, read-only RealSense frame transport from NUC to workstation.

Wire format: four-byte network-order JSON header length; UTF-8 JSON header;
then raw contiguous RGB uint8 camera arrays. The header includes geometry,
per-camera capture timestamps (used as change identifiers, NOT cross-host clocks),
health and intrinsics. No pickle or executable payloads.

The recorder samples the latest received frames without network operations in its
record/control thread. Camera capture and reconnection remain on the NUC.
"""
from __future__ import annotations

import json
import logging
import socket
import struct
import threading
import time
from typing import Dict, List, Optional

import numpy as np

from workstation.lerobot_recorder.config import CameraSpec, RecorderConfig

logger = logging.getLogger(__name__)
_MAX_HEADER = 32768
_MAX_FRAME_BYTES = 16 * 1024 * 1024
_PROTOCOL = 1


def recv_exact(sock: socket.socket, length: int) -> bytes:
    if length < 0 or length > 64 * 1024 * 1024:
        raise ValueError(f"invalid packet size: {length}")
    buf = bytearray(length)
    offset = 0
    while offset < length:
        count = sock.recv_into(memoryview(buf)[offset:])
        if not count:
            raise ConnectionError("camera stream closed")
        offset += count
    return bytes(buf)


def recv_header(sock: socket.socket) -> dict:
    length = struct.unpack("!I", recv_exact(sock, 4))[0]
    if not 0 < length <= _MAX_HEADER:
        raise ValueError(f"invalid camera header size: {length}")
    header = json.loads(recv_exact(sock, length).decode("utf-8"))
    if header.get("version") != _PROTOCOL:
        raise ValueError("unsupported camera stream protocol version")
    return header


def read_packet(sock: socket.socket, specs: List[CameraSpec]) -> tuple[dict, Dict[str, np.ndarray]]:
    header = recv_header(sock)
    expected = {s.key: s for s in specs}
    frames: Dict[str, np.ndarray] = {}
    cameras = header.get("cameras", [])
    seen = set()
    for item in cameras:
        key = item["key"]
        if key in seen:
            raise ValueError(f"duplicate remote camera {key!r}")
        seen.add(key)
        shape = tuple(item["shape"])
        length = int(item["nbytes"])
        if length < 0 or length > _MAX_FRAME_BYTES:
            raise ValueError(f"camera {key}: bad remote payload size {length}")
        if key in expected:
            spec = expected[key]
            if spec.serial and item.get("serial") != spec.serial:
                raise ValueError(f"camera {key}: NUC serial does not match workstation configuration")
            if shape != (spec.height, spec.width, 3):
                raise ValueError(f"camera {key}: unexpected remote shape {shape}")
            if length != int(np.prod(shape)):
                raise ValueError(f"camera {key}: bad remote payload size {length}")
            frames[key] = np.frombuffer(recv_exact(sock, length), dtype=np.uint8).reshape(shape).copy()
        else:
            # The server may stream more cameras than the client needs (e.g. the
            # agentview-only calibration GUI). Consume but don't retain extras.
            recv_exact(sock, length)
    if set(frames) != set(expected):
        raise ValueError(f"remote cameras missing: {sorted(set(expected) - set(frames))}")
    return header, frames


class RemoteCameraManager:
    """CameraManager-compatible receiver; no RealSense or GUI dependencies."""

    def __init__(self, cfg: RecorderConfig) -> None:
        self.cfg = cfg
        self.specs = cfg.cameras
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sock: Optional[socket.socket] = None
        self._last: Dict[str, np.ndarray] = {}
        self._stamp: Dict[str, float] = {}
        self._source_stamp: Dict[str, float] = {}
        self._intrinsics: Dict[str, dict] = {}
        self._connected = False
        self._server_healthy = False
        self._packet_time = 0.0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._receive_loop, name="remote-cameras", daemon=True)
        self._thread.start()

    def _receive_loop(self) -> None:
        while not self._stop.is_set():
            try:
                with socket.create_connection((self.cfg.camera_host, self.cfg.camera_port), timeout=2.0) as sock:
                    self._sock = sock
                    sock.settimeout(3.0)
                    logger.info("remote camera stream connected: %s:%s", self.cfg.camera_host, self.cfg.camera_port)
                    while not self._stop.is_set():
                        header, frames = read_packet(sock, self.specs)
                        timestamp = time.monotonic()
                        with self._lock:
                            selected = {spec.key for spec in self.specs}
                            for item in header["cameras"]:
                                key = item["key"]
                                if key not in selected:
                                    continue
                                source_time = item.get("stamp")
                                # A repeated camera frame must not become a fresh stamp
                                # merely because another network packet arrived.
                                if source_time is not None and self._source_stamp.get(key) != source_time:
                                    self._stamp[key] = timestamp
                                    self._source_stamp[key] = source_time
                                self._last[key] = frames[key]
                                if isinstance(item.get("intrinsics"), dict):
                                    self._intrinsics[key] = dict(item["intrinsics"])
                            self._server_healthy = all(
                                item.get("healthy", False)
                                for item in header["cameras"] if item["key"] in selected
                            )
                            self._connected = True
                            self._packet_time = timestamp
            except (OSError, ConnectionError, ValueError, KeyError, TypeError) as exc:
                if not self._stop.is_set():
                    logger.warning("remote camera stream unavailable: %s", exc)
            finally:
                self._sock = None
                with self._lock:
                    self._connected = False
                    self._server_healthy = False
            self._stop.wait(1.0)

    def stop(self) -> None:
        self._stop.set()
        sock = self._sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3.5)
        self._thread = None

    def read(self) -> Dict[str, np.ndarray]:
        with self._lock:
            return {
                spec.key: self._last[spec.key].copy()
                if spec.key in self._last
                else np.zeros((spec.height, spec.width, 3), np.uint8)
                for spec in self.specs
            }

    @property
    def healthy(self) -> bool:
        now = time.monotonic()
        with self._lock:
            return (
                self._connected
                and self._server_healthy
                and now - self._packet_time < 2.0
                and all(spec.key in self._last and now - self._stamp.get(spec.key, 0.0) < 2.0 for spec in self.specs)
            )

    def stamps(self) -> Dict[str, float]:
        with self._lock:
            return dict(self._stamp)

    def age_s(self) -> Dict[str, float]:
        now = time.monotonic()
        with self._lock:
            return {key: now - t for key, t in self._stamp.items()}

    def intrinsics(self, key: str) -> Optional[dict]:
        with self._lock:
            value = self._intrinsics.get(key)
            return dict(value) if value is not None else None

    @property
    def image_keys(self) -> List[str]:
        return [spec.key for spec in self.specs]

    def shape_of(self, key: str) -> tuple:
        spec = next(spec for spec in self.specs if spec.key == key)
        return (spec.height, spec.width, 3)


def probe_remote(cfg: RecorderConfig) -> dict:
    """Lightweight remote presence probe for the existing GUI setup indicator."""
    total = len(cfg.cameras)
    try:
        with socket.create_connection((cfg.camera_host, cfg.camera_port), timeout=1.0) as sock:
            sock.settimeout(2.0)
            header = recv_header(sock)  # header arrives before the raw image payload
        present = {item["key"]: item for item in header.get("cameras", [])}
        missing = [
            spec.key for spec in cfg.cameras
            if spec.key not in present
            or not present[spec.key].get("healthy", False)
            or present[spec.key].get("stamp") is None
            or (spec.serial and present[spec.key].get("serial") != spec.serial)
        ]
        return {"found": total - len(missing), "total": total, "missing": missing}
    except (OSError, ConnectionError, ValueError, KeyError, TypeError) as exc:
        return {"found": 0, "total": total, "missing": [spec.key for spec in cfg.cameras], "error": str(exc)}
