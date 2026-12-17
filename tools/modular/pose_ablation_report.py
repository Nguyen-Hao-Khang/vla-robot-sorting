"""Paired report for the pose-head ablation and per-stage timing of the modular system.

Usage:
    python3 -B pose_ablation_report.py LANGUAGE_RUN GEOMETRY_RUN [--reference EARLIER_LANGUAGE_RUN]

LANGUAGE_RUN uses the learned pose head on SmolVLA features (policy_mode 'language').
GEOMETRY_RUN replaces that head with region geometry and training medians (policy_mode 'geometry-pose').
Both runs must use the same manifest, implementation and simulator settings, so each turn is a matched pair.
Every turn is a distinct scene, so turns are independent pairs for the exact McNemar test.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from compare_scenario_runs import checked, read_run

COHORTS = ('single-en', 'single-vi', 'robust', 'group', 'dense', 'negative')
SETTINGS = ('operator', 'headless', 'device', 'group_reacquisition', 'group_preflight')


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def exact_mcnemar(only_a, only_b):
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def rate(k, n):
    lo, hi = wilson(k, n)
    return f'{k}/{n} ({100 * k / n:.1f}%, Wilson 95% {100 * lo:.1f}-{100 * hi:.1f}%)'


def quantile(values, q):
    values = sorted(values)
    if not values:
        return float('nan')
    position = (len(values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def cohort_of(key):
    return next(c for c in COHORTS if key.startswith(c + '-'))


def paired_table(rows_a, rows_b, label_a, label_b):
    lines = [f'cohort | {label_a} | {label_b} | only {label_a} | only {label_b} | exact McNemar p']
    groups = defaultdict(list)
    for key in rows_a:
        groups[cohort_of(key)].append(key)
    groups['primary single (en+vi)'] = groups['single-en'] + groups['single-vi']
    groups['all positive'] = [k for k in rows_a if not rows_a[k]['negative']]
    for name in (*COHORTS, 'primary single (en+vi)', 'all positive'):
        keys = groups[name]
        if not keys:
            continue
        a = sum(rows_a[k]['success'] for k in keys)
        b = sum(rows_b[k]['success'] for k in keys)
        only_a = sum(rows_a[k]['success'] and not rows_b[k]['success'] for k in keys)
        only_b = sum(rows_b[k]['success'] and not rows_a[k]['success'] for k in keys)
        lines.append(f'{name} | {rate(a, len(keys))} | {rate(b, len(keys))} | {only_a} | {only_b} | '
                     f'{exact_mcnemar(only_a, only_b):.3g}')
    return lines


def lifted_table(rows_a, rows_b, label_a, label_b):
    lines = [f'cohort | all targets lifted, {label_a} | all targets lifted, {label_b} | motion started (both runs)']
    for name in COHORTS[:-1]:
        keys = [k for k in rows_a if cohort_of(k) == name]
        if not keys:
            continue
        lift_a = sum(bool(rows_a[k]['diagnostics'].get('all_targets_lifted')) for k in keys)
        lift_b = sum(bool(rows_b[k]['diagnostics'].get('all_targets_lifted')) for k in keys)
        started = sum(bool(rows_a[k]['diagnostics'].get('motion_started'))
                      and bool(rows_b[k]['diagnostics'].get('motion_started')) for k in keys)
        lines.append(f'{name} | {lift_a}/{len(keys)} | {lift_b}/{len(keys)} | {started}/{len(keys)}')
    return lines


def timing_lines(rows, label):
    stages = defaultdict(list)
    walls = defaultdict(list)
    for row in rows.values():
        for step in row['rounds']:
            prediction = step.get('prediction', {})
            ready = prediction.get('status') == 'ready'
            for stage, value in prediction.get('timing_ms', {}).items():
                stages[(stage, ready)].append(value)
            if 'predict_wall_s' in step:
                walls['policy request round trip (s)'].append(step['predict_wall_s'])
            if 'rollout_wall_s' in step:
                walls['rollout wall time (s)'].append(step['rollout_wall_s'])
            result = step.get('result', {})
            for field, name in (('nominal_episode_time_s', 'planned motion time (s)'),
                                ('episode_time_s', 'simulated motion time (s)'),
                                ('wall_motion_s', 'wall-clock motion time with display (s)')):
                if result.get(field) is not None:
                    walls[name].append(result[field])
    if not stages:
        return [f'{label}: no timing_ms fields; this run predates the timing instrumentation.']
    lines = [f'{label}: policy worker stages in ms (requests that returned a pose / all requests)',
             'stage | n ready | median | p90 | max | n all | median all']
    order = ('parse', 'frame', 'proposals', 'selection', 'pose', 'refine', 'end', 'total')
    for stage in order:
        ready = stages.get((stage, True), [])
        every = ready + stages.get((stage, False), [])
        if not every:
            continue
        lines.append(f'{stage} | {len(ready)} | {quantile(ready, .5):.1f} | {quantile(ready, .9):.1f} | '
                     f'{max(ready) if ready else float("nan"):.1f} | {len(every)} | {quantile(every, .5):.1f}')
    lines.append(f'{label}: wall-clock per round')
    lines.append('measure | n | median | p90 | min | max')
    for name, values in walls.items():
        lines.append(f'{name} | {len(values)} | {quantile(values, .5):.2f} | {quantile(values, .9):.2f} | '
                     f'{min(values):.2f} | {max(values):.2f}')
    return lines


def same_settings(run_a, run_b, protocol_a, protocol_b):
    checked(protocol_a['manifest_sha256'] == protocol_b['manifest_sha256'], 'The manifests differ')
    checked(all(protocol_a.get(f) == protocol_b.get(f) for f in SETTINGS), 'The simulator execution settings differ')
    checked((run_a / 'IMPLEMENTATION.sha256').read_bytes() == (run_b / 'IMPLEMENTATION.sha256').read_bytes(),
            'The implementations differ')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('language', type=Path)
    parser.add_argument('geometry', type=Path)
    parser.add_argument('--reference', type=Path, help='earlier language run on the same manifest')
    args = parser.parse_args()
    _, protocol_l, _, language = read_run(args.language)
    _, protocol_g, _, geometry = read_run(args.geometry)
    checked(protocol_l.get('policy_mode') == 'language', 'The first run must use the learned pose head')
    checked(protocol_g.get('policy_mode') == 'geometry-pose', 'The second run must use the geometry pose baseline')
    same_settings(args.language, args.geometry, protocol_l, protocol_g)
    sources = {step['prediction'].get('pose_source') for row in geometry.values() for step in row['rounds']}
    checked('pose-head' not in sources, 'The geometry run contains poses from the learned head')

    out = ['# Pose-head ablation', '',
           f'Learned pose head: {args.language}', f'Geometry-only pose: {args.geometry}', '',
           '## Task success, paired by turn (same scene and command)']
    out += paired_table(language, geometry, 'pose head', 'geometry')
    out += ['', '## Lifting, by cohort']
    out += lifted_table(language, geometry, 'pose head', 'geometry')
    out += ['', '## Timing']
    out += timing_lines(language, 'pose head run') + [''] + timing_lines(geometry, 'geometry run')
    if args.reference:
        _, protocol_r, _, reference = read_run(args.reference)
        checked(protocol_r['manifest_sha256'] == protocol_l['manifest_sha256'], 'The reference manifest differs')
        out += ['', '## Reproducibility: this pose-head run against the earlier run',
                'The implementation differs only by timing fields and the disabled baseline switch.']
        out += paired_table(reference, language, 'earlier run', 'this run')
    text = '\n'.join(out) + '\n'
    print(text, end='')
    (args.geometry / 'POSE-ABLATION.md').write_text(text, encoding='utf8')
    summary = {'language_run': str(args.language), 'geometry_run': str(args.geometry),
               'pairs': {k: [language[k]['success'], geometry[k]['success']] for k in sorted(language)}}
    (args.geometry / 'pose-ablation-pairs.json').write_text(json.dumps(summary, indent=1), encoding='utf8')


if __name__ == '__main__':
    main()
