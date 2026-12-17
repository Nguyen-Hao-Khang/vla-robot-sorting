"""Recount the saved E1/E2 episodes and independently verify their pairing."""
from collections import Counter
import json
from pathlib import Path
import sys


def paired(a, b, keys):
    return all(a.get(key) == b.get(key) for key in keys)


def check(root):
    files = {'E1-new': 'varied/vla-heldout.jsonl', 'E1-template': 'train-style/vla-train.jsonl',
             'E1-clean': 'clean/vla-clean.jsonl', 'E2-ACT': 'varied/act.jsonl'}
    expected = {'E1-new': (29, 28), 'E1-template': (27, 25), 'E1-clean': (27, 28), 'E2-ACT': (0, 0)}
    rows = {}
    for name, file in files.items():
        data = [json.loads(line) for line in (root / file).read_text(encoding='utf8').splitlines() if line]
        counts = Counter(row['language'] for row in data)
        required = {'en': 30} if name == 'E2-ACT' else {'en': 30, 'vi': 30}
        if counts != required or len({row['seed'] for row in data}) != len(data):
            raise ValueError(f'{name}: invalid denominator or duplicate seed')
        for row in data:
            if row.get('failure_phase') == 'harness error' or type(row.get('success')) is not bool:
                raise ValueError(f"{name}: invalid outcome for {row['seed']}")
            before, after, dest = row['before'], row['after'], row['destination']
            placed = sorted(item for item in row['targets'] if after.get(item) == dest and before.get(item) != dest)
            intruders = sorted(item for item, where in after.items() if item not in placed
                               and where not in ('table', 'off table') and before.get(item) != where)
            recomputed = bool(placed and not intruders and row['gripper_released'] and row['target_resting']
                              and not row['safety_stop'] and not row['timed_out'] and not row['execution_error'])
            if recomputed != row['success'] or placed != row['placed'] or intruders != row['intruders']:
                raise ValueError(f"{name}: recomputed outcome contradicts recorded verdict for {row['seed']}")
        success = tuple(sum(row['success'] and row['language'] == lang for row in data) for lang in ('en', 'vi'))
        if success != expected[name]:
            raise ValueError(f'{name}: counted {success}, previous report {expected[name]}')
        print(f"{name}: EN {success[0]}/30" + (f", VI {success[1]}/30" if 'vi' in counts else ''))
        rows[name] = data
    main = {row['seed']: row for row in rows['E1-new']}
    goal = ('layout_seed', 'language', 'targets', 'destination')
    for key in ('E2-ACT', 'E1-clean'):
        if not all(paired(main[row['seed']], row, (*goal, 'plan_sha256')) for row in rows[key]):
            raise ValueError(f'{key}: recorded scene, goal or plan differs')
    template = {(row['layout_seed'], row['language'], tuple(row['targets']), row['destination'])
                for row in rows['E1-template']}
    authored = {(row['layout_seed'], row['language'], tuple(row['targets']), row['destination'])
                for row in rows['E1-new']}
    if authored != template or len(template) != 60:
        raise ValueError('E1 wording does not pair 60 layout/goal rows')
    print('E2: 30/30 exact seed/plan/goal pairs. E1 wording: 60/60 layout/goal pairs.')
    print('Verified existing records only. New simulator attempts are reported separately.')


if __name__ == '__main__':
    check(Path(sys.argv[1]))
