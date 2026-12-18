"""Draw operator audit cards and compare saved automatic and operator scores."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def draw(source, seed, count, strata=None):
    manifest = json.loads(source)
    cards = manifest['cards']
    checked(1 <= count <= len(cards), 'Sample size must be within the number of cards')
    rng = random.Random(seed)
    if strata:
        checked(sum(strata.values()) == count, 'Stratum counts must sum to sample size')
        indices = sorted(index for cohort, size in strata.items()
                         for index in rng.sample([i for i, card in enumerate(cards) if card.get('cohort') == cohort], size))
    else:
        indices = sorted(rng.sample(range(len(cards)), count))
    sample = {**manifest, 'cards': [cards[index] for index in indices]}
    sample['operator_draw'] = {'source_sha256': digest(source), 'seed': seed, 'count': count}
    if strata:
        sample['operator_draw']['strata'] = strata
    return sample


def read_run(directory):
    content = (directory / 'scenario-manifest.json').read_bytes()
    protocol = json.loads((directory / 'scenario-protocol.json').read_bytes())
    checked(protocol['manifest_sha256'] == digest(content), f'Manifest hash mismatch in {directory}')
    manifest = json.loads(content)
    expected = {f'{card["id"]}.{number}': (card, turn) for card in manifest['cards']
                for number, turn in enumerate(card['turns'], start=1)}
    rows = {}
    for line in (directory / 'scenario-results.jsonl').read_text(encoding='utf8').splitlines():
        result = json.loads(line)
        key = result['id']
        checked(key in expected and key not in rows, f'Unexpected or duplicate turn {key} in {directory}')
        card, turn = expected[key]
        reference_text = result.get('declared_text', result['text']) if protocol.get('operator_paraphrase') else result['text']
        checked(type(result['success']) is bool and result['scene'] == card['id']
                and reference_text == turn['text'].strip()
                and result['negative'] is ('refusal' in turn), f'Turn does not match its manifest at {key}')
        rows[key] = result
    checked(rows.keys() == expected.keys(), f'Incomplete run in {directory}, {len(rows)}/{len(expected)} turns')
    return content, protocol, manifest, rows


def compare(automatic, operator):
    base_bytes, base_protocol, base_manifest, baseline = read_run(automatic)
    _, manual_protocol, manual_manifest, observed = read_run(operator)
    checked(base_protocol['operator'] is False and manual_protocol['operator'] is True
            and not base_protocol['headless'] and not manual_protocol['headless']
            and not manual_protocol.get('operator_paraphrase'),
            'Use the graphical automatic run and a graphical operator run')
    checked(base_protocol.get('policy_mode') == manual_protocol.get('policy_mode')
            and base_protocol.get('group_reacquisition') == manual_protocol.get('group_reacquisition')
            and base_protocol.get('group_preflight') == manual_protocol.get('group_preflight'),
            'Automatic and operator policy modes differ')
    checked(base_protocol.get('device') in ('cpu', 'cuda') and base_protocol['device'] == manual_protocol.get('device'),
            'Model devices are missing or different')
    checked((automatic/'IMPLEMENTATION.sha256').read_bytes() == (operator/'IMPLEMENTATION.sha256').read_bytes(),
            'Different implementation fingerprints')
    selection = manual_manifest.get('operator_draw')
    if selection:
        checked(manual_manifest == draw(base_bytes, selection['seed'], selection['count'], selection.get('strata')),
                'Operator manifest differs from its declared draw')
    else:
        checked(manual_manifest == base_manifest, 'Use the full manifest or a recorded draw from it')

    for negative, label in ((False, 'positive'), (True, 'negative')):
        full = [row for row in baseline.values() if row['negative'] is negative]
        paired = Counter((baseline[key]['success'], row['success']) for key, row in observed.items()
                         if row['negative'] is negative)
        total = sum(paired.values())
        print(f'{label}: automatic full {sum(row["success"] for row in full)}/{len(full)}')
        if total:
            auto = paired[True, True] + paired[True, False]
            manual = paired[True, True] + paired[False, True]
            print(f'  Paired automatic {auto}/{total}, operator {manual}/{total}, delta {(manual-auto)/total:+.1%}')
            print(f'  Both pass {paired[True, True]}, both fail {paired[False, False]}, '
                  f'auto only {paired[True, False]}, operator only {paired[False, True]}')
    drifts = []
    for key, row in observed.items():
        original = baseline[key]
        # Compare initial state on the first turn. Later turns depend on execution.
        if '.1' == key[-2:] and 'before_xyz' in row and 'before_xyz' in original:
            checked(row['before_xyz'].keys() == original['before_xyz'].keys(), f'Different inventory at {key}')
            drifts.append(max(math.dist(xyz, original['before_xyz'][name])
                              for name, xyz in row['before_xyz'].items()))
        if row['success'] != original['success']:
            print(f'  Disagreement {key}: {original["status"]} / {row["status"]}')
    if drifts:
        print(f'Initial pose drift on {len(drifts)} paired cards: max {1000 * max(drifts):.2f} mm')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    sampler = actions.add_parser('draw')
    sampler.add_argument('manifest', type=Path)
    sampler.add_argument('output', type=Path)
    sampler.add_argument('--seed', type=int, required=True)
    sampler.add_argument('--count', type=int, required=True)
    comparator = actions.add_parser('compare')
    comparator.add_argument('automatic', type=Path)
    comparator.add_argument('operator', type=Path)
    args = parser.parse_args()
    try:
        if args.action == 'draw':
            sample = draw(args.manifest.read_bytes(), args.seed, args.count)
            with args.output.open('x', encoding='ascii') as file:
                json.dump(sample, file, indent=2)
            print(f'Operator sample: {len(sample["cards"])} cards | {digest(args.output.read_bytes())}')
        else:
            compare(args.automatic, args.operator)
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(2, f'Comparison error: {exc}\n')


if __name__ == '__main__':
    main()
