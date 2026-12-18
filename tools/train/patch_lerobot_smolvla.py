#!/usr/bin/env python3
"""Idempotently patch installed LeRobot (commit e581c1d) for SmolVLA ROI crops and 2-group LR.

Adds:
  1. SmolVLAConfig.image_crops: dict[str, list[int]]
     (e.g. {"observation.images.camera2": [0, 220, 35, 295]})
  2. SmolVLAConfig.optimizer_lr_vlm: float = 1e-5
  3. SmolVLAPolicy.prepare_images(): validates the (240, 320) input shape, logs once,
     and slices [y1:y2, x1:x2]
  4. SmolVLAPolicy.get_optim_params(): splits VLM and other parameters into two LR groups
     when the VLM is unfrozen

Safe to run multiple times across Windows, Ubuntu, Kaggle, and Modal.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _smolvla_dir() -> Path:
    spec = importlib.util.find_spec("lerobot.policies.smolvla")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("lerobot.policies.smolvla not found in current Python environment")
    return Path(next(iter(spec.submodule_search_locations)))


def patch_config(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    if "image_crops:" in text and "optimizer_lr_vlm:" in text:
        return False
    anchor = (
        "    # Image preprocessing\n    resize_imgs_with_padding: tuple[int, int] = (512, 512)\n"
    )
    replacement = (
        anchor
        + "    image_crops: dict[str, list[int]] = field(default_factory=dict)\n"
        + "    optimizer_lr_vlm: float = 1e-5\n"
    )
    if anchor not in text:
        raise RuntimeError(f"Anchor not found in {path}")
    path.write_text(text.replace(anchor, replacement, 1), encoding="utf-8")
    return True


def patch_modeling(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    changed = False

    # 1. Patch get_optim_params for 2-group LR
    old_optim = "    def get_optim_params(self) -> dict:\n        return self.parameters()\n"
    new_optim = (
        "    def get_optim_params(self):\n"
        "        vlm_ids = {id(p) for p in self.model.vlm_with_expert.vlm.parameters()}\n"
        "        rest = [p for p in self.parameters()"
        " if p.requires_grad and id(p) not in vlm_ids]\n"
        "        vlm = [p for p in self.parameters() if p.requires_grad and id(p) in vlm_ids]\n"
        '        groups = [{"params": rest}]\n'
        "        if vlm:\n"
        '            groups.append({"params": vlm, "lr": self.config.optimizer_lr_vlm})\n'
        '        if not getattr(self, "_logged_optim_groups", False):\n'
        "            self._logged_optim_groups = True\n"
        '            summary = [(len(g["params"]), sum(p.numel() for p in g["params"]),'
        ' g.get("lr", self.config.optimizer_lr)) for g in groups]\n'
        '            print(f"[SmolVLA] Optimizer param groups (tensors, params, lr):'
        ' {summary}", flush=True)\n'
        "        return groups\n"
    )
    if "self.model.vlm_with_expert.vlm.parameters()" not in text:
        if old_optim not in text:
            raise RuntimeError(f"get_optim_params anchor not found in {path}")
        text = text.replace(old_optim, new_optim, 1)
        changed = True

    # 2. Patch prepare_images for static ROI crop before resize_with_pad
    old_prep = (
        "        for key in present_img_keys:\n"
        "            img = batch[key][:, -1, :, :, :] if batch[key].ndim == 5 else batch[key]\n"
        "            if img.dtype == torch.uint8:\n"
        "                img = img.to(torch.float32) / 255.0\n"
        "            if self.config.resize_imgs_with_padding is not None:\n"
    )
    new_prep = (
        "        for key in present_img_keys:\n"
        "            img = batch[key][:, -1, :, :, :] if batch[key].ndim == 5 else batch[key]\n"
        "            if img.dtype == torch.uint8:\n"
        "                img = img.to(torch.float32) / 255.0\n"
        '            crop = getattr(self.config, "image_crops", {}).get(key)\n'
        "            if crop:\n"
        "                assert img.shape[-2:] == (240, 320), (\n"
        '                    f"Expected (240, 320) before image_crops for {key},'
        ' got {tuple(img.shape[-2:])}"\n'
        "                )\n"
        "                y1, y2, x1, x2 = crop\n"
        "                img = img[:, :, y1:y2, x1:x2]\n"
        '                logged = getattr(self, "_logged_image_crops", set())\n'
        "                if key not in logged:\n"
        "                    logged.add(key)\n"
        "                    self._logged_image_crops = logged\n"
        '                    print(f"[SmolVLA] Cropped {key} (240, 320) ->'
        ' {tuple(img.shape[-2:])} using {crop}", flush=True)\n'
        "            if self.config.resize_imgs_with_padding is not None:\n"
    )
    if "image_crops" not in text:
        if old_prep not in text:
            raise RuntimeError(f"prepare_images anchor not found in {path}")
        text = text.replace(old_prep, new_prep, 1)
        changed = True

    if changed:
        path.write_text(text, encoding="utf-8")
    return changed


def main() -> int:
    pkg = _smolvla_dir()
    c_changed = patch_config(pkg / "configuration_smolvla.py")
    m_changed = patch_modeling(pkg / "modeling_smolvla.py")
    print(f"PATCH_SMOLVLA_OK dir={pkg} config_changed={c_changed} modeling_changed={m_changed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
