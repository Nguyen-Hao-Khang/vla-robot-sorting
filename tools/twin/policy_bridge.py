#!/usr/bin/env python3
# ruff: noqa: E501
"""Serve a trained LeRobot policy (ACT / SmolVLA / Ash) to the RoboTwin evaluator.

Run the server in the LeRobot environment and ``tools/twin/twin_eval.py`` in the RoboTwin
environment on the same Ubuntu host. For Ash, the default is one action per prediction chunk
before replanning from the next camera/state observation, for a closed-loop control cycle.

Protocol (localhost only): each message is a 4-byte big-endian length followed by UTF-8 JSON.
Request  {"state": [D floats], "images": {"wrist": <base64 JPEG>, ...}, "task": "..."}
Response {"action": [D floats]} or {"error": "..."}; {"reset": true} clears the policy queue.
"""

from __future__ import annotations

import argparse
import base64
import json
import socket
import struct
import sys
from pathlib import Path

MAX_MESSAGE = 32 * 1024 * 1024


def send_message(sock: socket.socket, payload: dict) -> None:
    data = json.dumps(payload).encode("utf-8")
    sock.sendall(struct.pack(">I", len(data)) + data)


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks, remaining = [], size
    while remaining:
        chunk = sock.recv(min(remaining, 1 << 20))
        if not chunk:
            raise ConnectionError("connection closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_message(sock: socket.socket) -> dict:
    (size,) = struct.unpack(">I", _recv_exact(sock, 4))
    if size > MAX_MESSAGE:
        raise ValueError(f"message too large ({size} bytes)")
    return json.loads(_recv_exact(sock, size).decode("utf-8"))


def parse_address(text: str) -> tuple[str, int]:
    host, _, port = text.rpartition(":")
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("the policy server must be on localhost")
    return host, int(port)


class PolicyClient:
    """Twin side: encode an observation, receive one joint-position action."""

    def __init__(self, address: str, timeout_s: float = 30.0) -> None:
        self.sock = socket.create_connection(parse_address(address), timeout=timeout_s)

    def reset(self) -> None:
        send_message(self.sock, {"reset": True})
        recv_message(self.sock)

    def act(self, state, images: dict, task: str) -> list[float]:
        import cv2

        encoded = {}
        for name, rgb in images.items():
            ok, jpeg = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                raise RuntimeError(f"JPEG encoding failed for camera {name}")
            encoded[name] = base64.b64encode(jpeg.tobytes()).decode()
        send_message(
            self.sock, {"state": [float(v) for v in state], "images": encoded, "task": task}
        )
        reply = recv_message(self.sock)
        if "error" in reply:
            raise RuntimeError(f"policy server: {reply['error']}")
        return [float(v) for v in reply["action"]]

    def close(self) -> None:
        self.sock.close()


class PolicyRunner:
    """Server side (LeRobot env): load a checkpoint and map observations to actions."""

    def __init__(
        self,
        checkpoint: Path,
        device: str = "auto",
        camera_map: dict[str, str] | None = None,
        policy_format: str = "auto",
        gripper_mode: str = "continuous",
        action_steps: int = 1,
    ) -> None:
        import torch

        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        checkpoint = Path(checkpoint).expanduser().resolve()
        if policy_format not in {"auto", "lerobot", "ash"}:
            raise ValueError("policy_format must be 'auto', 'lerobot', or 'ash'")
        if gripper_mode not in {"continuous", "binary"}:
            raise ValueError("gripper_mode must be 'continuous' or 'binary'")
        if action_steps < 1:
            raise ValueError("action_steps must be at least 1")
        self.action_steps = action_steps
        has_ash_files = (checkpoint / "ash_lerobot.py").is_file() and (
            checkpoint / "panthera_mapping.json"
        ).is_file()
        if policy_format == "auto":
            policy_format = "ash" if has_ash_files else "lerobot"
        if policy_format == "ash":
            if not has_ash_files:
                raise FileNotFoundError(
                    f"Ash checkpoint needs ash_lerobot.py and panthera_mapping.json in {checkpoint}"
                )
            self._load_ash(checkpoint, device, camera_map, gripper_mode, action_steps)
        else:
            self._load_lerobot(checkpoint, camera_map)

    def _load_lerobot(self, checkpoint: Path, camera_map: dict[str, str] | None) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        cfg = PreTrainedConfig.from_pretrained(str(checkpoint))
        cfg.device = str(self.device)
        self.policy = get_policy_class(cfg.type).from_pretrained(str(checkpoint), config=cfg)
        self.policy.to(self.device).eval()
        # Processor pipelines save their original training device. Override it so a
        # checkpoint trained on CUDA can also be loaded on a CPU-only machine.
        processor_overrides = {"device_processor": {"device": str(self.device)}}
        self.pre, self.post = make_pre_post_processors(
            cfg,
            pretrained_path=str(checkpoint),
            preprocessor_overrides=processor_overrides,
            postprocessor_overrides=processor_overrides,
        )
        # SmolVLA pads "empty_camera_*" inputs itself; camera_map maps twin camera -> policy camera.
        self.image_keys = [
            k
            for k in cfg.input_features
            if k.startswith("observation.images.") and "empty_camera" not in k
        ]
        self.input_features = cfg.input_features
        self.camera_map = camera_map or {}
        self.policy_type = cfg.type
        self.policy_format = "lerobot"

    def _load_ash(
        self,
        checkpoint: Path,
        device: str,
        camera_map: dict[str, str] | None,
        gripper_mode: str,
        action_steps: int,
    ) -> None:
        import json
        import sys

        mapping = json.loads((checkpoint / "panthera_mapping.json").read_text(encoding="utf-8"))
        spec = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        if int(spec.get("action_dim", -1)) != 7 or int(spec["lerobot"].get("state_dim", 7)) != 7:
            raise ValueError("Ash Panthera checkpoint must use six joints plus one gripper")
        grip_map = mapping.get("gripper_mapping", {})
        if grip_map.get("ash_to_dataset") != "1.0 - value":
            raise ValueError("Ash checkpoint is missing the verified Ash-to-Panthera gripper mapping")
        if str(checkpoint) not in sys.path:
            sys.path.insert(0, str(checkpoint))
        from ash_lerobot import AshPolicy

        self.policy = AshPolicy.from_pretrained(
            str(checkpoint), device=device, n_action_steps=action_steps
        )
        self.policy.to(self.device).eval()
        self.pre, self.post = self.policy.make_processors()
        policy_cameras = spec["lerobot"]["cameras"]
        dataset_to_policy = mapping.get("camera_mapping", {})
        prefix = "observation.images."
        default_map = {
            source.removeprefix(prefix): target.removeprefix(prefix)
            for source, target in dataset_to_policy.items()
        }
        self.camera_map = camera_map or default_map
        self.image_keys = [key.removeprefix(prefix) for key in policy_cameras]
        missing_mappings = [key for key in self.image_keys if key not in self.camera_map.values()]
        if missing_mappings:
            raise ValueError(f"No twin camera mapping for Ash camera(s): {missing_mappings}")
        self.gripper_mode = gripper_mode
        self.policy_type = "AshPolicy"
        self.policy_format = "ash"

    def _act_ash(self, state: list[float], images: dict[str, bytes], task: str) -> list[float]:
        import io

        import numpy as np
        from PIL import Image

        raw_state = np.asarray(state, dtype=np.float32).reshape(-1)
        if raw_state.shape != (7,) or not np.isfinite(raw_state).all():
            raise ValueError(f"Ash expects seven finite Panthera state values, got {raw_state.shape}")
        ash_state = raw_state.copy()
        # Panthera records 1=open/0=closed; Ash uses 0=open/1=closed.
        ash_state[-1] = 1.0 - ash_state[-1]
        renamed = {self.camera_map.get(name, name): data for name, data in images.items()}
        observation = {"observation.state": ash_state, "task": task}
        for camera in self.image_keys:
            if camera not in renamed:
                raise KeyError(f"missing twin camera for Ash input '{camera}' (received {list(images)})")
            with Image.open(io.BytesIO(renamed[camera])) as image:
                observation[f"observation.images.{camera}"] = np.asarray(image.convert("RGB"))

        with self.torch.inference_mode():
            action = self.post(self.policy.select_action(self.pre(observation)))
        action = np.asarray(self.torch.as_tensor(action).detach().cpu(), dtype=np.float32).reshape(-1)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError(f"Ash returned an invalid action vector: shape={action.shape}")
        # Return the gripper to the simulator's Panthera convention and keep it within
        # the normalized actuator range; the eval runner also applies joint safety checks.
        action[-1] = float(np.clip(1.0 - action[-1], 0.0, 1.0))
        if self.gripper_mode == "binary":
            action[-1] = 1.0 if action[-1] >= 0.5 else 0.0
        return [float(value) for value in action]

    def reset(self) -> None:
        self.policy.reset()

    def act(self, state: list[float], images: dict[str, bytes], task: str) -> list[float]:
        if self.policy_format == "ash":
            return self._act_ash(state, images, task)
        import io

        import numpy as np
        try:
            from lerobot.utils.control_utils import predict_action
        except ModuleNotFoundError:
            # LeRobot moved control utilities under ``common`` in newer releases.
            from lerobot.common.control_utils import predict_action
        from PIL import Image

        observation = {"observation.state": np.asarray(state, np.float32)}
        renamed = {self.camera_map.get(name, name): data for name, data in images.items()}
        for key in self.image_keys:
            camera = key.removeprefix("observation.images.")
            if camera not in renamed:
                # This training setup has two physical cameras. The SmolVLA
                # checkpoint retains camera3 as an intentionally empty slot.
                if camera != "camera3":
                    raise KeyError(f"missing camera '{camera}' (policy expects {self.image_keys})")
                _, height, width = self.input_features[key].shape
                observation[key] = np.zeros((height, width, 3), dtype=np.uint8)
                continue
            with Image.open(io.BytesIO(renamed[camera])) as img:
                observation[key] = np.asarray(img.convert("RGB"))
        action = predict_action(
            observation, self.policy, self.device, self.pre, self.post, False, task=task
        )
        return [float(v) for v in action.reshape(-1).tolist()]


def parse_camera_map(text: str) -> dict[str, str]:
    pairs = [item.split("=", 1) for item in text.split(",") if item.strip()]
    if any(len(p) != 2 or not p[0].strip() or not p[1].strip() for p in pairs):
        raise ValueError("camera map must look like wrist=camera1,workspace=camera2")
    return {a.strip(): b.strip() for a, b in pairs}


def serve(runner: PolicyRunner, port: int) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", port))
        server.listen(1)
        print(
            f"POLICY_SERVER_READY type={runner.policy_type} cameras={runner.image_keys} "
            f"action_steps={runner.action_steps} port={port}",
            flush=True,
        )
        while True:
            conn, _ = server.accept()
            with conn:
                while True:
                    try:
                        request = recv_message(conn)
                    except (ConnectionError, struct.error):
                        break
                    try:
                        if request.get("reset"):
                            runner.reset()
                            send_message(conn, {"ok": True})
                            continue
                        images = {
                            k: base64.b64decode(v) for k, v in request.get("images", {}).items()
                        }
                        action = runner.act(request["state"], images, request.get("task", ""))
                        send_message(conn, {"action": action})
                    except Exception as exc:  # report to the client, keep serving
                        send_message(conn, {"error": f"{type(exc).__name__}: {exc}"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="serve a LeRobot checkpoint (run in the LeRobot env)")
    s.add_argument("--checkpoint", type=Path, required=True)
    s.add_argument("--port", type=int, default=5555)
    s.add_argument("--device", default="auto")
    s.add_argument(
        "--action-steps",
        type=int,
        default=1,
        help="Ash-only actions executed before replanning; 1 uses each fresh observation",
    )
    s.add_argument(
        "--policy-format",
        choices=("auto", "lerobot", "ash"),
        default="auto",
        help="auto-detect Ash checkpoints by their ash_lerobot.py and mapping sidecar",
    )
    s.add_argument(
        "--gripper-mode",
        choices=("continuous", "binary"),
        default="continuous",
        help="Ash-only output mode after mapping/clipping to Panthera's 1=open convention",
    )
    s.add_argument(
        "--camera-map",
        default="",
        help="twin=policy camera names; Ash reads the checkpoint mapping by default",
    )
    args = parser.parse_args(argv)
    serve(
        PolicyRunner(
            args.checkpoint,
            args.device,
            parse_camera_map(args.camera_map),
            policy_format=args.policy_format,
            gripper_mode=args.gripper_mode,
            action_steps=args.action_steps,
        ),
        args.port,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
