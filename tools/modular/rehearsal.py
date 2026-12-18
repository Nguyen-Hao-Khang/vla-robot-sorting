"""Thirty fresh tabletop layouts with a predeclared, scorable prompt schedule."""
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, replace
import json
import hashlib
from math import sqrt
import random
import os
from pathlib import Path
import select
import shutil
import sys
from unittest.mock import patch


PROFILES = ('reference', 'prism', 'tabletop', 'lighting', 'camera-25-rectified', 'combined')


@dataclass(frozen=True)
class Trial:
    scene: int
    slot: int
    profile: str
    plan: object
    kind: str
    allowed: tuple = ()
    empty: bool = False

    @property
    def ident(self):
        return f'{self.scene:02d}.{self.slot}'

    def card(self):
        cmd = self.plan.command
        return {'id': self.ident, 'scene': self.scene, 'slot': self.slot, 'seed': self.plan.seed,
                'profile': self.profile, 'language': cmd.language, 'kind': self.kind, 'example': cmd.text,
                'targets': () if self.allowed else cmd.targets,
                'destination': None if self.allowed else cmd.destination, 'expected_status': self.allowed}


def build(te):
    st = te.st
    trials = []
    for index in range(30):
        number = index + 1
        profile = PROFILES[index % len(PROFILES)]
        criterion = ('colour', 'shape', 'size')[index // 2 % 3]
        for attempt in range(300):
            seed = 933100000 + 1000 * index + attempt
            rng = random.Random(seed)
            scene = st.sample_scene(rng, (3, 4), (2, 3), 'kit-v0')
            if profile in ('prism', 'combined') and not any(o.shape == 'triangular prism' for o in scene.objects):
                continue
            memberships = [(value, st.class_members(scene, criterion, value))
                           for value in sorted({obj.attribute(criterion) for obj in scene.objects})]
            double = [(value, members) for value, members in memberships if len(members) == 2]
            if double:
                break
        else:
            raise RuntimeError(f'No qualifying seeded layout for scene {number}')
        value, members = rng.choice(double)
        targets = list(scene.objects)
        rng.shuffle(targets)
        # In geometry cases at least one of the three single-object prompts must actually grasp a prism.
        if profile in ('prism', 'combined'):
            targets.sort(key=lambda obj: obj.shape != 'triangular prism')
        trays = list(scene.containers)
        rng.shuffle(trays)
        group_language = 'vi' if index % 2 == 0 else 'en'
        singles = ('en', 'vi', 'vi') if group_language == 'en' else ('vi', 'en', 'en')

        for slot, (obj, language) in enumerate(zip(targets[:3], singles, strict=True), 1):
            tray = trays[(slot - 1) % len(trays)]
            options = st.object_references(scene, obj.name)
            attrs = min(options, key=lambda ref: (len(ref), ref))
            dest = ('position', tray.position)
            obj_text = st.describe_object(attrs, language, definite=True)
            tray_text = st.describe_container(dest, tray, language)
            text = f'G\u1eafp {obj_text} v\xe0o {tray_text}.' if language == 'vi' else f'Pick up {obj_text} and put it into the {tray_text}.'
            command = st.Command(text, language, 'object', (obj.name,), tray.name, attrs, dest)
            plan = te.EpisodePlan(seed, scene, command, f'{seed}/layout', obj.name)
            trials.append(Trial(number, slot, profile, plan, 'single'))

        tray = trays[-1]
        group_attrs, dest = ((criterion, value),), ('position', tray.position)
        obj_text = st.describe_object(group_attrs, group_language, definite=True).removeprefix('the ')
        tray_text = st.describe_container(dest, tray, group_language)
        text = (f'G\u1eafp t\u1ea5t c\u1ea3 {obj_text} v\xe0o {tray_text}.' if group_language == 'vi'
                else f'Put all {obj_text}s into the {tray_text}.')
        command = st.Command(text, group_language, 'class', members, tray.name, group_attrs, dest)
        plan = te.EpisodePlan(seed, scene, command, f'{seed}/layout', members[0])
        trials.append(Trial(number, 4, profile, plan, 'group'))

        # Interleave five boundary classes. Use English and Vietnamese in every class.
        edge = (index // 6 + index % 6) % 5
        if edge == 0:
            kind, allowed = 'empty', ('none-visible',)
        elif edge == 1:
            kind, allowed = 'absent', ('none-visible', 'ambiguous')
            absent = next(colour for colour in ('red', 'blue', 'green', 'yellow', 'orange', 'purple')
                          if colour not in {obj.colour for obj in scene.objects})
            ref = (('colour', absent),)
            name = st.describe_object(ref, group_language, definite=True)
            text = f'G\u1eafp {name} v\xe0o {tray_text}.' if group_language == 'vi' else f'Put {name} into the {tray_text}.'
        elif edge == 2:
            kind, allowed = 'ambiguous', ('ambiguous',)
            text = f'G\u1eafp m\u1ed9t {obj_text} v\xe0o {tray_text}.' if group_language == 'vi' else f'Put an object that is {value} into the {tray_text}.'
            if group_language == 'en':
                text = f'Put the {obj_text} into the {tray_text}.'
        elif edge == 3:
            kind, allowed = 'incomplete', ('invalid-command',)
            text = f'G\u1eafp {obj_text}.' if group_language == 'vi' else f'Pick up the {obj_text}.'
        else:
            kind, allowed = 'negation', ('invalid-command',)
            text = (f'\u0110\u1eebng g\u1eafp {obj_text} v\xe0o {tray_text}.' if group_language == 'vi'
                    else f'Do not pick up the {obj_text} into the {tray_text}.')
        trials.append(Trial(number, 5, profile, replace(plan, command=replace(command, text=text)),
                            kind, allowed, empty=kind == 'empty'))
    return trials


def prompt(session, trial):
    card = trial.card()
    print(f"\nScene {trial.scene:02d}/30 | prompt {trial.slot}/5 | {trial.profile} | {trial.kind} | {card['language'].upper()}", flush=True)
    print(f"Goal: {', '.join(card['targets'])} -> {card['destination']}" if not trial.allowed
          else f"Boundary case: {trial.kind}. Keep the intent of the example.", flush=True)
    print(f"Example to paraphrase: {card['example']}", flush=True)
    while True:
        print('Command> ', end='', flush=True)
        while not select.select([sys.stdin], [], [], .04)[0]:
            session.render()
        raw = sys.stdin.readline()
        if not raw or raw.strip() == '/quit':
            return None
        if raw.strip():
            return raw.strip()


def import_prefix(source, destination, cards):
    matrix_file = source / 'rehearsal-matrix.json'
    records_file = source / 'rehearsal.jsonl'
    implementation = source / 'IMPLEMENTATION.sha256'
    if json.loads(matrix_file.read_text(encoding='utf8')) != cards:
        raise ValueError('Imported rehearsal does not match the current scene and prompt matrix')
    data = records_file.read_bytes()
    records = [json.loads(line) for line in data.decode('utf8').splitlines() if line]
    if not records or len(records) > len(cards):
        raise ValueError('No scored rehearsal prefix to import')
    for row, card in zip(records, cards):
        fields = ('id', 'scene', 'slot', 'seed', 'profile', 'kind', 'language', 'targets', 'destination')
        if (not all(row.get(field) == card[field] for field in fields)
                or row.get('manual') is not True or type(row.get('success')) is not bool
                or row.get('status') == 'harness-error' or not row.get('rounds')
                or row['profile'] in ('lighting', 'combined')):
            raise ValueError(f"Imported attempt {row.get('id')} is outside the compatible scored prefix")
    (destination / 'IMPORT-PROVENANCE.json').write_text(json.dumps({
        'source': str(source), 'imported_ids': [row['id'] for row in records],
        'source_jsonl_sha256': hashlib.sha256(data).hexdigest(),
        'source_implementation_sha256': hashlib.sha256(implementation.read_bytes()).hexdigest(),
    }, indent=2) + '\n', encoding='utf8')
    shutil.copyfile(implementation, destination / 'IMPORTED-IMPLEMENTATION.sha256')
    if (source / 'rehearsal-rgb').is_dir():
        shutil.copytree(source / 'rehearsal-rgb', destination / 'rehearsal-rgb')
    (destination / 'rehearsal.jsonl').write_bytes(data)
    print(f"REHEARSAL_IMPORTED {len(records)} scored attempts through {records[-1]['id']}", flush=True)


def replay_commands(directory, cards, manual, importing):
    target = directory / 'replay-prompts.json'
    source = os.getenv('VRS_REPLAY_PROMPTS')
    if not source and not target.exists():
        return {}
    if not manual or importing:
        raise ValueError('Prompt replay requires a manual session without score import')
    if source:
        origin = Path(source)
        if json.loads((origin / 'rehearsal-matrix.json').read_text(encoding='utf8')) != cards:
            raise ValueError('Replay scene matrix mismatch')
        lines = (origin / 'submitted-prompts.jsonl').read_text(encoding='utf8').splitlines()
        entries = [json.loads(line) for line in lines if line]
        if target.exists() and json.loads(target.read_text(encoding='utf8')) != entries:
            raise ValueError('Different replay text on resume')
        if not target.exists() and (directory / 'rehearsal.jsonl').exists():
            raise ValueError('Start replay in a new output directory')
    else:
        entries = json.loads(target.read_text(encoding='utf8'))
    if not entries or len(entries) > len(cards) or any(
            set(entry) != {'id', 'text'} or entry['id'] != card['id']
            or not isinstance(entry['text'], str) or not entry['text'].strip()
            for entry, card in zip(entries, cards)):
        raise ValueError('Expected a contiguous prefix of operator commands')
    if not target.exists():
        target.write_text(json.dumps(entries, indent=2), encoding='ascii')
    return {entry['id']: entry['text'] for entry in entries}


def run(session, worker, te, tk, de, *, manual, score_trial, is_fatal, preflight=None):
    import native
    from sim import geometry_overlay

    args = session.args
    trials = build(te)
    manifest = args.out / 'rehearsal-matrix.json'
    declaration = json.dumps([t.card() for t in trials], ensure_ascii=False, indent=2)
    if manifest.is_file() and manifest.read_text(encoding='utf8') != declaration:
        raise RuntimeError('Existing rehearsal manifest differs')
    manifest.write_text(declaration, encoding='utf8')
    path = args.out / 'rehearsal.jsonl'
    source = getattr(args, 'import_rehearsal', None)
    replay = replay_commands(args.out, json.loads(declaration), manual, source is not None)
    if source is not None:
        if not manual or path.exists():
            raise ValueError('An imported rehearsal prefix requires a new manual output directory')
        import_prefix(source, args.out, json.loads(declaration))
    previous = native.rows(path) if path.is_file() else []
    done = {row['id'] for row in previous}
    if len(done) != len(previous) or any(row['manual'] != manual for row in previous):
        raise RuntimeError('Existing rehearsal results have duplicate IDs or a different input mode')
    print(f'REHEARSAL_PLAN {len(done)}/{len(trials)} recorded.', flush=True)
    ready = False
    for trial in trials:
        if trial.ident in done:
            continue
        if replay and trial.ident not in replay and trials[len(replay)].ident == trial.ident:
            results = [r for r in native.rows(path) if r.get('replayed_text')]
            for kind in ('single', 'group', 'edge'):
                subset = [r for r in results if (r['kind'] == kind if kind != 'edge' else r['expected_status'])]
                valid = [r for r in subset if r['status'] != 'harness-error']
                print(f'REPLAY_RESULT {kind} {interval(valid)} errors={len(subset)-len(valid)}', flush=True)
        if shutil.disk_usage(args.out).free < 512 * 1024**2:
            raise OSError('DATA free space dropped below 512 MiB; results saved')
        plan = trial.plan
        if trial.empty:
            plan = replace(plan, scene=replace(plan.scene, objects=()))
        text = None
        try:
            with ExitStack() as stack:
                if trial.profile in ('prism', 'combined'):
                    stack.enter_context(geometry_overlay(te, te.ts))
                if trial.profile == 'combined':
                    friction = te.ts.grip_friction
                    stack.enter_context(patch.object(te.ts, 'grip_friction', lambda obj: .65 * friction(obj)))
                session.reset(te, plan, trial.profile, plan.seed)
                if not ready:
                    if manual:
                        print('GUI_PREFLIGHT: checking SAPIEN and both cameras before the first prompt.', flush=True)
                        session.check_display('initial-scene', 5)
                        session.reset(te, plan, trial.profile, plan.seed)
                        session.check_display('same-scene-reset', 3)
                    if preflight is not None:
                        preflight()
                        session.reset(te, plan, trial.profile, plan.seed)
                    print('REHEARSAL_READY. /quit saves progress.' if manual else 'REHEARSAL_READY.', flush=True)
                    ready = True
                initial = session.twin.objects_xyz()
                if trial.ident in replay:
                    text = replay[trial.ident]
                    print(f'REPLAY_TEXT {trial.ident} {text}', flush=True)
                else:
                    text = prompt(session, trial) if manual else plan.command.text
                if text is None:
                    return
                if manual:
                    native.append(args.out / 'submitted-prompts.jsonl', {'id': trial.ident, 'text': text})
                result = session.run(worker, te, tk, de, plan, text, trial.kind in ('group', 'empty'))
                if trial.slot == 1:
                    images = args.out / 'rehearsal-rgb'
                    images.mkdir(exist_ok=True)
                    shutil.copyfile(session.directory / 'workspace.jpg', images / f'{trial.scene:02d}.jpg')
                if trial.allowed:
                    entered_motion = any('stages' in step for step in result['rounds'])
                    result['success'] = result['status'] in trial.allowed and not entered_motion
                    result['entered_motion'] = entered_motion
                else:
                    result['initial_xyz'] = initial
                    result.update(score_trial(result, plan, te, session.twin))
        except (RuntimeError, ValueError, OSError, KeyError, AttributeError) as exc:
            if is_fatal(exc) or isinstance(exc, (BrokenPipeError, TimeoutError)) or worker.process.poll() is not None:
                raise
            result = {'status': 'harness-error', 'error': str(exc), 'success': False}
        result['replayed_text'] = trial.ident in replay
        native.append(path, {**trial.card(), **result, 'manual': manual, 'text': text})
        print(f"{trial.ident} {'PASS' if result['success'] else 'FAIL'} {result['status']} "
              f"{result.get('placed', '')} {result.get('error', '')}", flush=True)


def package_report(cards, records):
    if any(row.get('replayed_text') for row in records):
        for replayed in (True, False):
            subset = [r for r in records if bool(r.get('replayed_text')) == replayed
                      and r['kind'] == 'single' and r['status'] != 'harness-error']
            print(('Replayed operator text' if replayed else 'New operator text'), 'single:', interval(subset))
    by_id = {row['id']: row for row in records}
    categories = ('single', 'group', 'edge')
    for category in categories:
        subset = [card for card in cards if (card['kind'] == category if category != 'edge' else bool(card['expected_status']))]
        rows = [by_id[card['id']] for card in subset if card['id'] in by_id]
        valid = [row for row in rows if row['status'] != 'harness-error']
        print(f"Rehearsal {category}: {interval(valid)} scored | "
              f"planned {len(subset)} | harness errors {len(rows) - len(valid)} | missing {len(subset) - len(rows)}")
        for language in ('en', 'vi'):
            print(f"  {language}: {interval([row for row in valid if row['language'] == language])}")
    for profile in PROFILES:
        selected = [row for row in records if row['profile'] == profile and row['kind'] == 'single']
        print(f"  {profile} single: {sum(row['success'] for row in selected)}/{len(selected)} attempted")
    pairs = [[by_id.get(f'{scene:02d}.{slot}') for slot in (1, 2)] for scene in range(1, 31)]
    paired = [pair for pair in pairs if all(row and row['status'] != 'harness-error' for row in pair)]
    both = sum(all(row['pick_region_matches'] and row['tray_region_matches'] for row in pair) for pair in paired)
    print(f"Paired changed goal on same reset: {both}/{len(paired)} pairs matched both regions on both prompts")
    identical = sum(bool(a['rounds'][0]['workspace_sha256'])
                    and a['rounds'][0]['workspace_sha256'] == b['rounds'][0]['workspace_sha256'] for a, b in paired)
    print(f'  Byte-identical initial workspace images: {identical}/{len(paired)} pairs')
    if records:
        print('Statuses:', dict(Counter(row['status'] for row in records)))


def interval(rows):
    n = len(rows)
    k = sum(row['success'] for row in rows)
    if not n:
        return '0/0'
    p = k / n
    z2 = 1.96**2
    mid = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = 1.96 * sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return f'{k}/{n} ({p:.1%}, Wilson 95% {max(0., mid-half):.1%} to {min(1., mid+half):.1%})'
