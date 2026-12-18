"""Run actual SmolVLA actions with chunk-referenced Delta-EEF on a fixed kit slice."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import sys
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

PINNED = "vrs-fixed-rate-scoped.0Z2B7gfe/source"
BENCH = "vrs-gate3-smolvla-delta-eef-mix498"
BASE_SEED = 912440000
GEOMETRY_CASES = {912440008, 912440013, 912440100, 912440101}
EXTRA_PRISM_CASES = (
    (912440100, "en", "small yellow triangular prism"),
    (912440101, "vi", "large natural triangular prism"),
)
PRISMS_CM = {
    "large": (6.0, 3.0, 3.0, 3.0),  # base, triangular height, extrusion, half of base
    "small": (4.0, math.sqrt(3.0**2 - 2.0**2), 3.0, 2.0),
}


def prism_geometry(size):
    base, height, thickness, apex = (value * 0.01 for value in PRISMS_CM[size])
    corners = [(-base / 2, -height / 2), (base / 2, -height / 2), (apex - base / 2, height / 2)]
    vertices = [(x, y, z) for y in (thickness / 2, -thickness / 2) for x, z in corners]
    return vertices, (base / 2, thickness / 2, height / 2)


def geometry_overlay(te, ts):
    """Use the workbook side lengths and flat contact face in this process only."""
    st = te.st
    to_level, underlying_vertices = st.to_level, ts.mesh_vertices
    original_write = ts.write_mesh_files
    profile_objects = {}

    def measured_level(scene, *args, **kwargs):
        level = to_level(scene, *args, **kwargs)
        for obj in scene.objects:
            if obj.family == "kit-v0" and obj.shape == "triangular prism":
                profile_objects[obj.name] = obj.size
        updated = []
        for obj in level.objects:
            if obj.name in profile_objects and obj.shape == "prism":
                _, extents = prism_geometry(profile_objects[obj.name])
                obj = replace(
                    obj, radius=math.hypot(*extents[:2]), half_height=extents[2], half_extents=extents
                )
            updated.append(obj)
        return replace(level, objects=tuple(updated))

    def selected(obj):
        return obj.shape == "prism" and obj.name in profile_objects and obj.half_extents is not None

    def vertices(obj):
        if selected(obj):
            return prism_geometry(profile_objects[obj.name])[0]
        return underlying_vertices(obj)

    def write_mesh(obj, cache_dir):
        if not selected(obj):
            return original_write(obj, cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        rgb = "_".join(str(round(v * 1000)) for v in obj.rgb)
        stem = f"measured_prism_{profile_objects[obj.name]}_{rgb}"
        r, g, b = obj.rgb
        (cache_dir / f"{stem}.mtl").write_text(f"newmtl {stem}\nKd {r:.3f} {g:.3f} {b:.3f}\n")
        mesh = cache_dir / f"{stem}.obj"
        mesh.write_text(ts.mesh_obj_text(vertices(obj), ts.PRISM_FACES, stem))
        return mesh

    stack = ExitStack()
    stack.enter_context(patch.object(st, "to_level", measured_level))
    stack.enter_context(patch.object(ts, "mesh_vertices", vertices))
    stack.enter_context(patch.object(ts, "write_mesh_files", write_mesh))
    return stack


def get_check(data):
    sys.path.insert(0, str(data / "DAMH-Bridge/vla-ubuntu-check"))
    import check

    return check


def run_server(data, args):
    from probe import load_runner

    check = get_check(data)
    bridge = check.imports(data)

    class ChunkRunner(bridge.DeltaEEFPolicyRunner):
        def __init__(self):
            super().__init__(
                args.checkpoint, "cuda", {"wrist": "camera1", "workspace": "camera2"}, n_action_steps=8,
            )
            self.integrate = check.chunk_delta_adapter(bridge)

        def reset(self):
            super().reset()
            self.integrate = check.chunk_delta_adapter(bridge)

        def act(self, state, images, task):
            if self._step_count == 0:
                seed = int.from_bytes(hashlib.sha256(task.encode("utf-8")).digest()[:4], "little")
                self.torch.manual_seed(seed)
            # Exactly the tested 8-step integration; PolicyRunner still supplies every action.
            with patch.object(bridge.de, "apply_delta_eef", self.integrate):
                return super().act(state, images, task)

    with TemporaryDirectory(prefix="vrs-config-") as config_dir:
        def init_from_checkpoint(runner, checkpoint, device, camera_map, n_action_steps, temporal_ensemble):
            load_runner(
                bridge, checkpoint, Path(config_dir), device, n_action_steps,
                runner=runner, camera_map=camera_map,
            )

        with patch.object(bridge.pb.PolicyRunner, "__init__", init_from_checkpoint):
            runner = ChunkRunner()
        bridge.pb.serve(runner, args.port)


def eval_cases(data, args):
    check = get_check(data)
    check.imports(data)
    import collect_scoped_pilot as scoped
    import twin_eval as te
    import twin_scene as ts

    cases = [
        scoped.scoped_plan(te, BASE_SEED + i, *cell, {})
        for i, cell in enumerate(scoped.cells()) if cell[0] == "kit-v0"
    ]
    cases.extend(scoped.scoped_plan(te, seed, "kit-v0", lang, target, {})
                 for seed, lang, target in EXTRA_PRISM_CASES)
    if args.measured:
        cases = [p for p in cases if p.seed in GEOMETRY_CASES]
    before = te.run

    def launch(opts):
        opts.family, opts.language, opts.command_source = "kit-v0", "mixed", "scoped-dev-builtin"
        return before(opts)

    cli = [
        "run", "--seed", "91244", "--robotwin-root", str(args.robotwin), "--out", str(args.out),
        "--executor", "policy", "--fixed-rate", "--checkpoint", args.checkpoint_label,
        "--policy-server", f"127.0.0.1:{args.port}",
    ]
    context = geometry_overlay(te, ts) if args.measured else nullcontext()
    print("KIT_PLANS", [p.seed for p in cases], "MEASURED_PRISMS", args.measured, flush=True)
    with context, patch.object(te, "episode_plans", return_value=cases), patch.object(te, "run", launch):
        return te.main(cli)


def records(path):
    if not path.is_file():
        return {}
    return {r["seed"]: r for r in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())}


def summarize(data, out):
    baseline = records(data / "DAMH-Bridge/incoming" / BENCH / "dev_16.jsonl")
    new, measured = records(out / "kit-reference.jsonl"), records(out / "kit-measured.jsonl")
    lines = ["One episode = one policy rollout, success judged by frozen harness."]
    historical = {s: r for s, r in baseline.items() if r["family"] == "kit-v0"}
    pairs = sorted(s for s in historical.keys() & new.keys()
                   if historical[s]["plan_sha256"] == new[s]["plan_sha256"])
    measurements = sorted(s for s in new.keys() & measured.keys()
                          if new[s]["plan_sha256"] == measured[s]["plan_sha256"])

    def line(name, data_rows):
        rows = list(data_rows)
        n = len(rows)
        return f"{name}: đúng vật={sum(r['target_selected'] for r in rows)}/{n} | nhấc={sum(r['grasped'] for r in rows)}/{n} | xong={sum(r['success'] for r in rows)}/{n}"

    lines.extend([
        f"Historical paired plans: {len(pairs)}/8",
        line("Old bridge, matched", (historical[s] for s in pairs)),
        line("Chunk8, matched", (new[s] for s in pairs)),
        line("Chunk8, original scene full", new.values()),
        f"Geometry paired plans: {len(measurements)}/4",
        line("Original geometry, matched", (new[s] for s in measurements)),
        line("Measured prism geometry, matched", (measured[s] for s in measurements)),
        line("Measured prism geometry, recorded", measured.values()),
    ])
    for label, group in (("chunk8", new), ("geometry", measured)):
        for row in group.values():
            if not row["success"]:
                lines.append(f"{label} {row['seed']}: {row['failure_phase']}; {row.get('execution_error')}")
    if len(new) < 10:
        lines.append("INCOMPLETE - see run.log, policy.log.")
    elif not any(r["target_selected"] for r in new.values()):
        lines.append("No correct lift on the kit slice. See offline probe; avoid a full training run based solely on replay.")
    else:
        lines.append("Review matched kit results before extending to other families.")
    (out / "SUMMARY.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("serve", "eval", "summary", "self-test"))
    parser.add_argument("--data", type=Path, default=Path("/mnt/data"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-label", default="smolvla-delta-eef-mix498-010000-chunk8")
    parser.add_argument("--robotwin", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int, default=5584)
    parser.add_argument("--measured", action="store_true")
    a = parser.parse_args()
    if a.stage == "serve":
        run_server(a.data, a)
    elif a.stage == "eval":
        return eval_cases(a.data, a)
    elif a.stage == "summary":
        summarize(a.data, a.out)
    else:
        check = get_check(a.data)
        check.self_test(a.data)
        for size, want in (("small", (0.04, 0.03, math.sqrt(5) / 100)), ("large", (0.06, 0.03, 0.03))):
            pts, _ = prism_geometry(size)
            observed = [max(v[i] for v in pts) - min(v[i] for v in pts) for i in range(3)]
            assert all(math.isclose(x, y) for x, y in zip(observed, want, strict=True))
        print("MEASURED_PRISM_DIMENSIONS_OK")


if __name__ == "__main__":
    raise SystemExit(main())

