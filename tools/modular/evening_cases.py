"""Freeze and verify fresh bilingual wood-kit cases for the native appearance harness."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import unicodedata

import native


SCHEMA = "fresh-kit-v0-bilingual-v1"
FAMILY = "kit-v0"
N_LAYOUTS = 30
FIRST_LAYOUT_SEED = 918120000
SOURCE_SHA = "bd77f39603b51a8cbcf18d85b4f1e23b842cf16dc9edc031ee0d60453f47320a"
ROBOTWIN_SHA = "89e320336a4ea4c7e4110193f3a10c155071519f2f0dfc27181b35fce054ca5a"
LABELS = "DAMH-Bridge/vla-sim-next/KIT-KEYPOSES.jsonl"
COLLECTIONS = ("vrs-paired-cf-20261205", native.BATCH)
FIRST_DEV_LAYOUT_SEED = 918220000
FIRST_FORMAL_LAYOUT_SEED = 919120000
PILOT_SUITES = ("report", "dev")
FORMAL_SUITES = ("formal-heldout", "formal-train-style")
FINAL_SUITES = ("final-wood-heldout", "final-wood-train-style")
DEMO_SUITE = "wood-demo"
CONFIRM_SUITE = "prism-confirmation"
EXTENDED_SUITE = "prism-extended"
COMBINED_SUITE = "wood-grasp-combined"
LARGE_SUITE = "wood-large-cuboid"
WOOD_SUITES = (CONFIRM_SUITE, EXTENDED_SUITE, COMBINED_SUITE, LARGE_SUITE)
ALL_SUITES = PILOT_SUITES + FORMAL_SUITES + WOOD_SUITES + FINAL_SUITES + (DEMO_SUITE,)
TEMPLATE_BANK_SHA = "e66c92c0c0a94cb891306880c509932e6aa252a111f52fcaf49a95249753028e"
DEV_TARGETS = ("small yellow half cylinder", "large green cuboid",
               "small orange half cylinder", "small blue cuboid")
TEMPLATES = {
    "en": (
        "Lift {obj} off the table, then set it inside the {dest}.",
        "For this move, pick up {obj} and set it in the {dest}.",
        "Take {obj} from the table and put it into the {dest}.",
    ),
    "vi": (
        "Nhấc {obj} khỏi bàn, rồi đặt vào {dest}.",
        "Lượt này, hãy gắp {obj} rồi đặt vào {dest} nhé.",
        "Lấy {obj} trên bàn và chuyển vào {dest}.",
    ),
}
FORMAL_HELDOUT_TEMPLATES = {
    "en": (
        "Pick up {obj}. Leave it inside the {dest}.",
        "Could you lift {obj} and gently place it into the {dest}?",
        "Move {obj} from its spot on the table into the {dest}.",
        "Grab {obj}, then lower it into the {dest}.",
        "Using the gripper, transfer {obj} into the {dest}.",
    ),
    "vi": (
        "Gắp {obj} lên. Đặt vật đó vào {dest}.",
        "Bạn gắp {obj} lên rồi nhẹ nhàng đặt vào {dest} được không?",
        "Chuyển {obj} từ vị trí trên bàn vào {dest}.",
        "Gắp {obj}, sau đó hạ xuống trong {dest}.",
        "Dùng tay gắp chuyển {obj} vào {dest}.",
    ),
}
FINAL_TEMPLATES = {
    'en': ('Take hold of {obj} and lower it to rest in the {dest}.',
           'With the gripper, lift {obj} and release it inside the {dest}.',
           'Transfer {obj} from the workbench and leave it inside the {dest}.'),
    'vi': ('Kẹp chắc {obj} rồi hạ xuống trong {dest}.',
           'Dùng hàm kẹp nhấc {obj} lên rồi nhả vào {dest}.',
           'Chuyển {obj} từ mặt bàn và để vật nằm trong {dest}.')}
CONFIRM_TEMPLATES = {
    "en": (
        "Use the arm to pick up {obj}, then set it into the {dest}.",
        "Lift {obj} from the work surface and release it inside the {dest}.",
        "Please grasp {obj} and leave it resting inside the {dest}.",
    ),
    "vi": (
        "Dùng cánh tay nhấc {obj}, sau đó đặt vào {dest}.",
        "Nhấc {obj} khỏi mặt làm việc rồi thả vào {dest}.",
        "Hãy kẹp {obj} và để vật nằm yên trong {dest}.",
    ),
}
EXTENDED_TEMPLATES = {
    "en": (
        "Pick up {obj} with the gripper and let it go inside the {dest}.",
        "Lift {obj}, carry it over, and set it down in the {dest}.",
        "Place {obj} from the workbench inside the {dest}.",
    ),
    "vi": (
        "Dùng kẹp nhấc {obj} rồi nhả vào {dest}.",
        "Nhấc {obj}, đưa qua rồi đặt xuống trong {dest}.",
        "Đặt {obj} từ mặt bàn làm việc vào {dest}.",
    ),
}


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def make_cases(te, suite, bank=None):
    """Use a deterministic scene sequence with the same command semantics in both languages."""
    st = te.st
    first_seed, primaries = {
        "report": (FIRST_LAYOUT_SEED, (None,) * N_LAYOUTS),
        "dev": (FIRST_DEV_LAYOUT_SEED, DEV_TARGETS),
        "formal-heldout": (FIRST_FORMAL_LAYOUT_SEED, (None,) * N_LAYOUTS),
        "formal-train-style": (FIRST_FORMAL_LAYOUT_SEED, (None,) * N_LAYOUTS),
        "final-wood-heldout": (924120000, (None,) * N_LAYOUTS),
        "final-wood-train-style": (924120000, (None,) * N_LAYOUTS),
    }[suite]
    templates = FORMAL_HELDOUT_TEMPLATES if suite == "formal-heldout" else TEMPLATES
    if suite == FINAL_SUITES[0]:
        templates = FINAL_TEMPLATES
    training_style = suite in (FORMAL_SUITES[1], FINAL_SUITES[1])
    for index, primary in enumerate(primaries):
        layout = first_seed + 10 * index
        if primary is None:
            scene = st.sample_scene(random.Random(layout), family=FAMILY)
        else:
            for retry in range(100):
                scene = st.sample_scene(random.Random(f"{layout}/kit-target/{retry}"), family=FAMILY)
                if any(obj.name == primary for obj in scene.objects):
                    break
            else:
                raise ValueError(f"Could not generate DEV scene {layout} with target {primary}")
        command = st.make_command(scene, random.Random(f"{layout}/command"), "en", class_share=0,
                                  available={primary} if primary else None)
        (target,) = command.targets
        destination = scene.container(command.destination)
        layout_rng_seed = f"{layout}/layout"
        signature = native.layout_signature(
            te.ts.jittered_spawns(st.to_level(scene), random.Random(layout_rng_seed))
        )
        for offset, language in enumerate(native.LANGUAGES):
            obj = st.describe_object(command.object_reference, language, definite=True)
            dest = st.describe_container(command.container_reference, destination, language)
            if training_style:
                template = random.Random(f"{layout}/{language}/training-template").choice(
                    bank[language][command.kind]
                )
                text = template.format(obj=obj, dest=f"the {dest}" if language == "en" else dest)
                offset += len(native.LANGUAGES)
            else:
                choices = templates[language]
                text = choices[index % len(choices)].format(obj=obj, dest=dest)
            plan = te.EpisodePlan(layout + offset, scene, replace(command, language=language, text=text),
                                  layout_rng_seed, target)
            fingerprint = te.plan_fingerprint(plan)
            entry = {"seed": plan.seed, "layout_seed": layout, "language": language,
                     "task": text, "target": target, "destination": command.destination,
                     "plan_sha256": fingerprint}
            if suite in FORMAL_SUITES + FINAL_SUITES:
                entry["command_source"] = "generated-training-style" if training_style else "authored-held-out"
            yield entry, None, plan, fingerprint, signature


def verify_unexposed(data, cases, labels_path=None):
    """Check both episode identities and physical positions against the known source corpus."""
    reference_path = data / LABELS
    labels = native.rows(reference_path)
    if labels_path is not None and labels_path != reference_path:
        labels.extend(native.rows(labels_path))
    prior_seeds = {row["seed"] for row in labels}
    prior_layouts = {row["layout_seed"] for row in labels}
    prior_commands = {normalized(row["task"]) for row in labels}
    prior_positions = {json.dumps(row["audit_only"]["layout_positions_m_and_yaw_rad"])
                       for row in labels}
    incoming = data / "DAMH-Bridge/incoming"
    for batch in COLLECTIONS:
        for row in native.rows(incoming / batch / "collection.jsonl"):
            prior_seeds.add(row["seed"])
            prior_layouts.add(row["layout_seed"])
            if row["family"] == FAMILY:
                prior_commands.add(normalized(row["expert"]["text"]))

    native.by_seed(case[0] for case in cases)
    positions = {}
    for entry, _, plan, _, signature in cases:
        layout = entry["layout_seed"]
        key = json.dumps(signature)
        unseen_wording = entry.get("command_source") != "generated-training-style"
        if (plan.seed in prior_seeds or layout in prior_layouts or key in prior_positions
                or (unseen_wording and normalized(entry["task"]) in prior_commands)):
            raise ValueError(f"Fresh case overlaps prior kit material: {plan.seed}")
        if positions.setdefault(key, layout) != layout:
            raise ValueError(f"Duplicate physical layout for seed {plan.seed}")


def formal_cases(data, te, pilot, suites=FORMAL_SUITES):
    from evening_act import training_exclusion

    template_path = te.ROOT / "configs/command_templates.json"
    if hashlib.sha256(template_path.read_bytes()).hexdigest() != TEMPLATE_BANK_SHA:
        raise ValueError("Training-style command templates differ from the pinned collection bank")
    bank = te.st.load_template_bank(template_path)
    heldout = list(make_cases(te, suites[0]))
    train_style = list(make_cases(te, suites[1], bank))
    pilot_layouts = {case[0]["layout_seed"] for case in pilot}
    exposed_commands = {normalized(case[2].command.text) for case in pilot + train_style}
    for a, b in zip(heldout, train_style, strict=True):
        entry, _, held_plan, _, spawns = a
        train_entry, _, train_plan, _, train_spawns = b
        if (entry["layout_seed"] in pilot_layouts or entry["layout_seed"] != train_entry["layout_seed"]
                or spawns != train_spawns or held_plan.scene != train_plan.scene
                or held_plan.layout_rng_seed != train_plan.layout_rng_seed
                or replace(held_plan.command, text=train_plan.command.text) != train_plan.command):
            raise ValueError(f"Formal matched-phrasing layout mismatch for seed {held_plan.seed}")
        held_text = normalized(held_plan.command.text)
        st = te.st
        command = held_plan.command
        obj = st.describe_object(command.object_reference, command.language, definite=True)
        dest = st.describe_container(command.container_reference, held_plan.scene.container(command.destination),
                                     command.language)
        generated = bank[command.language][command.kind]
        rendered_train = {normalized(template.format(obj=obj, dest=f"the {dest}" if command.language == "en" else dest))
                          for template in generated}
        if held_text in exposed_commands or held_text in rendered_train:
            raise ValueError(f"Held-out command already occurs in pilot or training-style material: {held_plan.seed}")
    training_exclusion(data, heldout + train_style)
    return dict(zip(suites, (heldout, train_style), strict=True))


def confirmation_cases(te, *, extended=False, combined=False, large_only=False):
    """Deterministically match the prism/other target quotas before any rollout."""
    st = te.st
    first, quotas, templates = ((921120000, {True: 24, False: 36}, EXTENDED_TEMPLATES) if extended
                                else (920120000, {True: 12, False: 18}, CONFIRM_TEMPLATES))
    if combined:
        first = 922120000
        quotas = dict.fromkeys(('cylinder', 'cuboid', 'triangular prism', 'other'), 9)
        templates = {
            'en': ('Please move {obj} off the worktop and place it inside the {dest}.',
                   'Grip {obj}, bring it across the table, and release it into the {dest}.',
                   'Put {obj} down inside the {dest} after lifting it.'),
            'vi': ('Hãy chuyển {obj} khỏi mặt bàn rồi đặt vào {dest}.',
                   'Kẹp {obj}, đưa qua mặt bàn rồi nhả vào {dest}.',
                   'Sau khi nhấc {obj}, hãy đặt xuống bên trong {dest}.')}
    if large_only:
        first = 923120000
        quotas = {'large cuboid': 12, 'small cuboid': 6, 'triangular prism': 6, 'other': 6}
        templates = {
            'en': ('Take {obj} in the jaws and lower it into the {dest}.',
                   'Please lift {obj} clear of the table and let it rest inside the {dest}.'),
            'vi': ('Dùng hai hàm kẹp lấy {obj} rồi hạ vào {dest}.',
                   'Hãy nhấc {obj} lên khỏi bàn và để vật nằm yên trong {dest}.')}
    for index in range(1500 if combined or large_only else 600 if extended else 300):
        layout = first + 10 * index
        scene = st.sample_scene(random.Random(layout), family=FAMILY)
        command = st.make_command(scene, random.Random(f"{layout}/command"), "en", class_share=0)
        if command is None:
            continue
        (target,) = command.targets
        category = (next((kind for kind in ('triangular prism', 'cuboid', 'cylinder')
                          if target.endswith(' '+kind) and not target.endswith('half cylinder')), 'other')
                    if combined else target.endswith('triangular prism'))
        if large_only:
            if target.endswith(' cuboid'):
                category = 'large cuboid' if target.startswith('large ') else 'small cuboid'
            else:
                category = 'triangular prism' if target.endswith(' triangular prism') else 'other'
        if not quotas[category]:
            continue
        quotas[category] -= 1
        layout_rng_seed = f"{layout}/layout"
        signature = native.layout_signature(te.ts.jittered_spawns(st.to_level(scene), random.Random(layout_rng_seed)))
        for offset, language in enumerate(native.LANGUAGES):
            obj = st.describe_object(command.object_reference, language, definite=True)
            dest = st.describe_container(command.container_reference, scene.container(command.destination), language)
            choices = templates[language]
            text = choices[index % len(choices)].format(obj=obj, dest=dest)
            plan = te.EpisodePlan(layout + offset, scene, replace(command, language=language, text=text),
                                  layout_rng_seed, target)
            fingerprint = te.plan_fingerprint(plan)
            yield {"seed": plan.seed, "layout_seed": layout, "language": language, "task": text,
                   "target": target, "destination": command.destination, "plan_sha256": fingerprint,
                   "command_source": "authored-held-out"}, None, plan, fingerprint, signature
        if not any(quotas.values()):
            return
    raise ValueError("Could not satisfy the locked prism/other layout quotas")


def demo_cases(te):
    """Pick two distinct goals in each of two scenes before looking at rollouts."""
    st = te.st
    for index, language in enumerate(native.LANGUAGES):
        layout = 925120000 + index * 10
        layout_rng_seed = f"{layout}/layout"
        for retry in range(120):
            scene = st.sample_scene(random.Random(f'{layout}/demo/{retry}'), family=FAMILY)
            options = []
            for obj in scene.objects:
                cmd = st.make_command(scene, random.Random(f'{layout}/{retry}/{obj.name}'), language,
                                      class_share=0, available={obj.name})
                if cmd:
                    options.append(cmd)
            pair = next(((a, b) for i, a in enumerate(options) for b in options[i + 1:]
                         if a.targets != b.targets and a.destination != b.destination), None)
            if pair:
                break
        else:
            raise ValueError(f'No counterfactual demo pair for layout {layout}')
        signature = native.layout_signature(te.ts.jittered_spawns(st.to_level(scene), random.Random(layout_rng_seed)))
        for offset, command in enumerate(pair):
            (target,) = command.targets
            obj = st.describe_object(command.object_reference, language, definite=True)
            dest = st.describe_container(command.container_reference, scene.container(command.destination), language)
            text = (f'Please pick up {obj} and leave it in the {dest} for this demonstration.' if language == 'en'
                    else f'Hãy nhấc {obj} rồi đặt vào {dest}, giúp tôi.')
            plan = te.EpisodePlan(layout + offset, scene, replace(command, text=text), layout_rng_seed, target)
            fingerprint = te.plan_fingerprint(plan)
            yield {'seed': plan.seed, 'layout_seed': layout, 'language': language, 'task': text,
                   'target': target, 'destination': command.destination, 'plan_sha256': fingerprint,
                   'command_source': 'demo-authored'}, None, plan, fingerprint, signature


def freeze(data, te, suite, labels_path=None):
    if te.source_fingerprint() != SOURCE_SHA:
        raise ValueError("Twin sources differ from the pinned kit evaluation harness")
    suites = {name: list(make_cases(te, name)) for name in PILOT_SUITES}
    if suite in FORMAL_SUITES + WOOD_SUITES + FINAL_SUITES:
        suites.update(formal_cases(data, te, suites["report"] + suites["dev"]))
    if suite in WOOD_SUITES:
        from evening_act import training_exclusion

        if suite in (EXTENDED_SUITE, COMBINED_SUITE, LARGE_SUITE):
            suites[CONFIRM_SUITE] = list(confirmation_cases(te))
        if suite in (COMBINED_SUITE, LARGE_SUITE):
            suites[EXTENDED_SUITE] = list(confirmation_cases(te, extended=True))
        if suite == LARGE_SUITE:
            suites[COMBINED_SUITE] = list(confirmation_cases(te, combined=True))
        previous = [case for cohort in suites.values() for case in cohort]
        fresh = list(confirmation_cases(te, extended=suite == EXTENDED_SUITE, combined=suite == COMBINED_SUITE,
                                        large_only=suite == LARGE_SUITE))
        old_commands = {normalized(case[0]["task"]) for case in previous}
        old_layouts = {case[0]["layout_seed"] for case in previous}
        if any(normalized(case[0]["task"]) in old_commands or case[0]["layout_seed"] in old_layouts
               for case in fresh):
            raise ValueError("Confirmation cohort overlaps previously evaluated cases")
        training_exclusion(data, fresh)
        suites[suite] = fresh
    if suite in FINAL_SUITES:
        for name, flags in zip(WOOD_SUITES, ({}, {'extended': True}, {'combined': True}, {'large_only': True}), strict=True):
            suites[name] = list(confirmation_cases(te, **flags))
        prior = [case for cohort in suites.values() for case in cohort]
        suites.update(formal_cases(data, te, prior, FINAL_SUITES))
    if suite == DEMO_SUITE:
        suites[suite] = list(demo_cases(te))
    verify_unexposed(data, [case for cohort in suites.values() for case in cohort], labels_path)
    cases = suites[suite]
    manifest = {"schema": SCHEMA, "suite": suite, "family": FAMILY,
                "n_layouts": len(cases) // len(native.LANGUAGES),
                "source_sha256": SOURCE_SHA, "robotwin_source_sha256": ROBOTWIN_SHA,
                "cases": [case[0] for case in cases]}
    if suite in FORMAL_SUITES + FINAL_SUITES:
        manifest.update(command_source=cases[0][0]["command_source"],
                        training_style_template_bank_sha256=TEMPLATE_BANK_SHA)
    return manifest, cases


def load(path, data, te, labels_path=None):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("suite") not in ALL_SUITES:
        raise ValueError(f"Expected a pinned wood-kit case manifest: {path}")
    frozen, cases = freeze(data, te, manifest["suite"], labels_path)
    if manifest != frozen:
        raise ValueError(f"Fresh case manifest does not match the pinned case sequence: {path}")
    # native.simulate historically reads source pins from archive replay metadata.
    source = {"source_sha256": SOURCE_SHA, "robotwin_source_sha256": ROBOTWIN_SHA}
    return [({**entry, "replay": source}, folder, plan, plan_sha, signature)
            for entry, folder, plan, plan_sha, signature in cases]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/mnt/data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suite", choices=ALL_SUITES, default="report")
    args = parser.parse_args()
    data = args.data.resolve()
    *_, te, _ = native.imports(data)
    frozen, _ = freeze(data, te, args.suite)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(frozen, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
