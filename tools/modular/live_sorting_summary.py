"""Summarise the diagnostic cases without importing the simulator or model."""
import json
from pathlib import Path
import sys


def jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]


def report(directory, code):
    print(f'Process exit: {code}')
    scene_error = directory / 'scene-error.txt'
    if scene_error.is_file():
        print(scene_error.read_text(encoding='utf8').rstrip())
    inherited = directory / 'IMPORT-PROVENANCE.json'
    if inherited.is_file():
        provenance = json.loads(inherited.read_text(encoding='utf8'))
        print(f"Imported scored attempts: {len(provenance['imported_ids'])}; source: {provenance['source']}")
    parity = jsonl(directory / 'parity.jsonl')
    if parity:
        print(f"Frozen demo pose parity: {sum(row['match'] for row in parity)}/4")
    rehearsal_matrix = directory / 'rehearsal-matrix.json'
    if rehearsal_matrix.is_file():
        from rehearsal import package_report

        records = jsonl(directory / 'rehearsal.jsonl')
        print('Rehearsal input:', ('operator text' if records[0]['manual'] else 'preset text') if records else 'pending')
        if any(row.get('replayed_text') for row in records):
            print('Operator commands re-executed from saved text:', sum(bool(r.get('replayed_text')) for r in records))
        package_report(json.loads(rehearsal_matrix.read_text(encoding='utf8')), records)
    protocol_file = directory / 'scenario-protocol.json'
    if protocol_file.is_file():
        protocol = json.loads(protocol_file.read_text(encoding='ascii'))
        results = jsonl(directory / 'scenario-results.jsonl')
        print(f"Scenario manifest {protocol['manifest_sha256']} ({protocol['purpose']})")
        declaration = directory / 'scenario-manifest.json'
        if declaration.is_file():
            from collections import Counter
            from rehearsal import interval

            manifest = json.loads(declaration.read_bytes())
            cohort_sizes = Counter(card.get('cohort', 'development')
                                   for card in manifest['cards'] for _ in card['turns'])
            if len(cohort_sizes) > 1:
                for cohort, planned in cohort_sizes.items():
                    cohort_rows = [row for row in results if row.get('cohort') == cohort]
                    scored = [row for row in cohort_rows if row['status'] != 'harness-error']
                    counts = Counter(row['status'] for row in cohort_rows)
                    print(f"Scenario {cohort}: {interval(scored)} | planned {planned} | "
                          f"missing {planned-len(cohort_rows)} | statuses {dict(counts)}")
                    diagnostic = [row['diagnostics'] for row in scored if 'diagnostics' in row]
                    if diagnostic:
                        totals = {key: sum(row[key] for row in diagnostic) for key in diagnostic[0]}
                        print(f"  Positive diagnostics on {len(diagnostic)} attempts: {totals}")
                reference = [row for row in results if row.get('cohort') in ('single-en', 'single-vi')]
                if reference:
                    scored = [row for row in reference if row['status'] != 'harness-error']
                    expected = cohort_sizes['single-en'] + cohort_sizes['single-vi']
                    print(f"Scenario primary single: {interval(scored)} | planned {expected}")
        for negative, label in ((False, 'positive'), (True, 'negative')):
            rows = [row for row in results if row['negative'] == negative]
            planned = protocol[f'planned_{label}']
            print(f"Scenario {label}: {sum(row['success'] for row in rows)}/{planned} complete | "
                  f"{len(rows)}/{planned} recorded")
        for row in results:
            if not row['success']:
                print(f"  FAIL {row['id']} {row['status']}")
    probes = jsonl(directory / 'language.jsonl')
    for test in dict.fromkeys(row['test'] for row in probes):
        rows = [row for row in probes if row['test'] == test]
        print(f"Language {test}: {sum(row['pass'] for row in rows)}/{len(rows)}")
        for row in rows:
            if not row['pass']:
                print(f"  FAIL {row['status']} {row.get('text', '')}")
    matrix = directory / 'matrix.json'
    cases = json.loads(matrix.read_text(encoding='utf8')) if matrix.exists() else []
    results = {(row['profile'], row['seed']): row for row in jsonl(directory / 'assay.jsonl')}
    if cases:
        print('Diagnostic suite: fresh simulator scenes. Reported separately from the frozen E1/E2.')
    for profile in dict.fromkeys(case['profile'] for case in cases):
        cohort = [case for case in cases if case['profile'] == profile]
        rows = [results[(profile, case['seed'])] for case in cohort if (profile, case['seed']) in results]
        scored = [row for row in rows if row['status'] != 'harness-error']
        print(f"{profile}: complete {sum(row['success'] for row in scored)}/{len(cohort)} | "
              f"pick region {sum(row['pick_region_matches'] for row in scored)}/{len(cohort)} | "
              f"tray region {sum(row['tray_region_matches'] for row in scored)}/{len(cohort)} | "
              f"correct lift {sum(row['correct_lift'] for row in scored)}/{len(cohort)} | "
              f'harness errors {len(rows) - len(scored)} | missing {len(cohort) - len(rows)}')
        if profile not in ('reference', 'group'):
            paired = [(results[('reference', row['seed'])]['success'], row['success']) for row in scored
                      if ('reference', row['seed']) in results
                      and results[('reference', row['seed'])]['status'] != 'harness-error']
            print(f'  paired {len(paired)} | lost {paired.count((True, False))} | recovered {paired.count((False, True))}')
        for row in rows:
            if not row['success']:
                errors = [step.get('result', {}).get('execution_error') for step in row.get('rounds', ())]
                print(f"  FAIL {row['seed']} {row['status']} {row.get('error') or next((e for e in errors if e), '')}")
    for row in jsonl(directory / 'live-commands.jsonl'):
        print(f"Live scene {row['layout']}: {row['status']} | {len(row['rounds'])} round(s) | {row['text']}")


if __name__ == '__main__':
    report(Path(sys.argv[1]), int(sys.argv[2]))
