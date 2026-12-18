"""Free-command simulator demo with persistent scenes and recorded configuration."""
from copy import deepcopy
import random
import select
import sys
import unicodedata

import live_scenarios as scenarios
from live_commands import GROUP
import native

HELP = """Enter any sorting instruction. The state persists between instructions.
/scenes                       list the named scenario setups
/scene ID                     load a setup and reset
/reset                        restore the current setup and seed
/shuffle [SEED]                move the same objects, retain trays and visual setup
/new COUNT [SEED]              pick 1-22 pieces from the kit
/domain nominal|lab|stress     change the appearance and camera profile, then reset
/surface NAME                  white grey black light-wood medium-wood dark-wood
/light NAME                    diffuse window-left window-right warm mixed
/camera nominal|rectified|shift
/optics on|off                  enable synthetic RGB/zoom variation
/contact MASS FRICTION         change simulated object mass/friction multipliers
/speed VALUE                    set display speed from 0.25 to 2
/status                        print the active scene settings
/help                          show these commands
/quit                          close the simulator
Escape stops a motion. Reset before resuming after an interrupted motion.
"""


def seed_arg(value=None):
    if value is None:
        return random.SystemRandom().randrange(931000000, 932000000)
    if not value.isascii() or not value.isdecimal() or len(value) > 9:
        raise ValueError('Seed must be an integer of up to nine digits')
    return int(value)


def new_inventory(count, seed):
    if not 1 <= count <= 22:
        raise ValueError('Count must be between 1 and 22')
    items = [kit for kit, copies in enumerate(scenarios.COUNTS, start=1) for _ in range(copies)]
    return [{'id': f'p{index:02d}', 'kit': kit}
            for index, kit in enumerate(random.Random(seed).sample(items,count), start=1)]


def update_card(current, words, cards):
    action, *args = words
    if action == '/scene' and len(args) == 1 and args[0] in cards:
        return deepcopy(cards[args[0]])
    candidate = deepcopy(current)
    if action == '/reset' and not args:
        return candidate
    if action == '/shuffle' and len(args) <= 1:
        for item in candidate['objects']:
            item.pop('pose', None)
        candidate['placement_seed'] = seed_arg(args[0] if args else None)
    elif action == '/new' and len(args) in (1, 2):
        seed = seed_arg(args[1] if len(args) == 2 else None)
        candidate['objects'] = new_inventory(int(args[0]), seed)
        candidate.update(id=f'custom-{seed}', seed=seed, placement_seed=seed, training_band=False)
    elif action == '/domain' and len(args) == 1:
        domains = {
            'nominal': dict(surface='grey', light='diffuse', camera='nominal', optics=False,
                            sensor=False, mass_scale=1., friction_scale=1.),
            'lab': dict(surface='light-wood', light='window-left', camera='rectified', optics=True,
                        sensor=False, mass_scale=1., friction_scale=1.),
            'stress': dict(surface='dark-wood', light='mixed', camera='shift', optics=True,
                           sensor=False, mass_scale=1.18, friction_scale=.75),
        }
        if args[0] not in domains:
            raise ValueError('Choose nominal, lab or stress')
        candidate.update(domains[args[0]])
        candidate.pop('camera_shift_mm', None)
        candidate.pop('camera_aim_y_mm', None)
    elif action in ('/surface', '/light', '/camera') and len(args) == 1:
        candidate[action[1:]] = args[0]
        if action == '/camera' and args[0] == 'nominal':
            candidate.pop('camera_shift_mm', None)
            candidate.pop('camera_aim_y_mm', None)
    elif action == '/optics' and args in (['on'], ['off']):
        candidate.update(optics=args == ['on'], sensor=False)
    elif action == '/contact' and len(args) == 2:
        candidate.update(mass_scale=float(args[0]), friction_scale=float(args[1]))
    else:
        raise ValueError('Unknown scene or control. Type /help.')
    return candidate


def for_sandbox(card):
    # A dummy refusal makes the source compatible with the scenario schema.
    # Its text and goal never enter a policy request or a score.
    return {**card, 'turns': [{'text': 'Setup only.', 'refusal': 'invalid-command'}]}


def load_scene(session, te, card):
    from contextlib import ExitStack
    from pathlib import Path
    from unittest.mock import patch

    plan, poses = scenarios.compile_card(for_sandbox(card), te)
    for tray, declared, anchor in zip(card['trays'], plan.scene.containers,
                                     te.st.CONTAINER_X[len(card['trays'])], strict=True):
        tray['dx'], tray['dy'] = declared.xy[0] - anchor, declared.xy[1] + .20
    with ExitStack() as stack:
        if card.get('measured_prisms'):
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'vla-sim-next'))
            from sim import geometry_overlay

            stack.enter_context(geometry_overlay(te, te.ts))
        if card.get('friction_scale', 1.) != 1.:
            original = te.ts.grip_friction
            stack.enter_context(patch.object(te.ts, 'grip_friction',
                                           lambda obj: card['friction_scale'] * original(obj)))
        # Appearance is part of sandbox reset. The scene cache must rebuild
        # even when only the lighting or camera changed.
        session.scene_key = None
        profile = scenarios.reset_card(session, te, card, plan, poses)
    session.check_display(card['id'], 1.)
    return plan, profile


def run(session, worker, te, tk, de, manifest_path):
    _, manifest, _ = scenarios.load(manifest_path, te)
    cards = {card['id']: card for card in manifest['cards']}
    current = deepcopy(next(iter(cards.values())))
    plan, profile = load_scene(session, te, current)
    output = session.args.out / 'sandbox-events.jsonl'
    print(HELP, flush=True)
    print(f"SANDBOX_READY log={output}", flush=True)
    while True:
        print(f"sandbox {current['id']}> ", end='', flush=True)
        while not select.select([sys.stdin], [], [], .04)[0]:
            session.render()
        raw = sys.stdin.readline()
        if not raw:
            return
        line = unicodedata.normalize('NFC', raw.strip())
        if not line:
            continue
        if line == '/quit':
            return
        if line == '/help':
            print(HELP, flush=True)
            continue
        if line == '/scenes':
            print(' '.join(cards), flush=True)
            continue
        if line == '/status':
            print({key: current.get(key) for key in ('id','seed','placement_seed','surface',
                  'light','camera','optics','mass_scale','friction_scale')}, 'pieces', len(current['objects']),
                  'speed', session.playback_speed, flush=True)
            continue
        if line.startswith('/speed '):
            try:
                session.playback_speed = scenarios.number(float(line.split(maxsplit=1)[1]), .25, 2., 'speed')
            except ValueError as exc:
                print(f'CONTROL_ERROR {exc}', flush=True)
            continue
        if line.startswith('/') and not line.startswith('/all '):
            try:
                candidate = update_card(current, line.split(), cards)
                updated, new_profile = load_scene(session, te, candidate)
            except ValueError as exc:
                print(f'CONTROL_ERROR {exc}', flush=True)
                continue
            current, plan, profile = candidate, updated, new_profile
            native.append(output, {'kind': 'setup', 'command': line, 'scenario': current, 'profile': profile})
            continue
        forced_group = line.startswith('/all ')
        command = line.removeprefix('/all ').strip()
        result = session.run(worker, te, tk, de, plan, command,
                             forced_group or bool(GROUP.search(command)), retain_slots=True)
        native.append(output, {'kind': 'instruction', 'scenario': current, **result})
        print(f"STATUS {result['status']} | rounds={len(result['rounds'])}", flush=True)
        if result['status'] == 'operator-stop':
            print('Enter /reset to clear the stop before proceeding.', flush=True)
            # Pause free-text dispatch after Escape until the next reset.
            while True:
                print('Stopped. Enter /reset or /quit.> ', end='', flush=True)
                while not select.select([sys.stdin], [], [], .04)[0]:
                    session.render()
                resume = sys.stdin.readline()
                if not resume or resume.strip() == '/quit':
                    return
                if resume.strip() == '/reset':
                    plan, profile = load_scene(session, te, current)
                    break
