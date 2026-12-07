"""Render the published results table from audited measurements."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent
ANCHOR = '<!-- BEGIN MEASURED RESULTS -->'
END = '<!-- END MEASURED RESULTS -->'


def score(row, prefix=''):
    cases = [case for case in row['quality'] if case['kind'].startswith(prefix)]
    return sum(case['correct'] for case in cases), len(cases)


def range_text(values):
    lo, hi = min(values), max(values)
    return f'{lo:,}' if lo == hi else f'{lo:,}\u2013{hi:,}'


def context(rows):
    return range_text([request['context_tokens'] for row in rows for request in row['requests']])


def pooled(rows):
    return sum(row['accepted'] for row in rows) / sum(row['wall_s'] for row in rows)


def score_text(row, prefix=''):
    return '{}/{}'.format(*score(row, prefix))


def table_row(row):
    name = row['variant'].title()
    return (f"| {row['repeat']} | {name} | {context([row])} | {row['primed_tps']:.2f} | "
            f"{row['prefix_fill_s']:.2f} s | {row['tps_including_fill']:.2f} | "
            f"{score_text(row)} | {score_text(row, 'long-context lookup')} |")


def render(data):
    rows = data['eight_slot']
    before = sorted((row for row in rows if row['variant'] == 'before'), key=lambda r: r['repeat'])
    after = sorted((row for row in rows if row['variant'] == 'after'), key=lambda r: r['repeat'])
    status = data['eight_slot_status']
    heading = 'Preliminary' if status == 'preliminary' else 'Reproduced'
    over = sum(row['primed_tps'] > 200 for row in after)
    paired_after = [row for row in after if row['repeat'] in {control['repeat'] for control in before}]
    baseline, candidate = pooled(before), pooled(paired_after)
    quality = data['total_quality']
    total = sum(len(row['quality']) for row in before)
    lines = [f'## {heading} result at eight concurrent requests', '',
             f'**{over}/3 optimized runs exceeded 200 accepted tok/s with primed prefixes.** '
             f'The three optimized runs pooled **{pooled(after):.2f} tok/s**. '
             f'Across {len(before)} matched pairs, throughput moved from **{baseline:.2f}** to **{candidate:.2f} tok/s** '
             f'({(candidate / baseline - 1) * 100:+.1f}%). '
             f'The paired quality score moved from **{quality["before"]}/{total}** to **{quality["after"]}/{total}**. '
             'Both arms used the same synthetic throughput inputs, token counts and cache reuse within each pair.', '',
             '| Pair | Runtime | Actual context/request | Primed tok/s | Initial fill | Tok/s with fill | Quality | Retrieval |',
             '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    controls = {row['repeat']: row for row in before}
    for trial in after:
        repeat = trial['repeat']
        if repeat in controls:
            lines.append(table_row(controls[repeat]))
        else:
            lines.append(f'| {repeat} | Before, deferred | - | - | - | - | - | - |')
        lines.append(table_row(trial))
    postponed = data.get('deferred_starts', [])
    if any(not row['recovered'] for row in postponed):
        lines.extend(('', 'The baseline start in pair 3 was deferred by the lab RAM guard. Pair comparisons use '
                      'the two complete pairs. The three-run optimized result includes every completed rerun.'))
    elif postponed:
        lines.extend(('', 'The lab RAM guard deferred one or more starts. The affected arms resumed at the same pair '
                      'index and seed after memory recovered. The table shows the completed runs.'))
    lines.extend(('', '### Paired quality tradeoffs', '',
                  '| Pair | ARC before / after | Exact answers before / after | Matching answers | Improved | Regressed |',
                  '| ---: | --- | --- | ---: | ---: | ---: |'))
    for control, trial, pair in zip(before, paired_after, data['eight_slot_pairs'], strict=True):
        q = pair['quality']
        lines.append(f"| {pair['repeat']} | {score_text(control, 'ARC-')} / {score_text(trial, 'ARC-')} | "
                     f"{score_text(control, 'open ')} / {score_text(trial, 'open ')} | {q['same_answer']}/{q['cases']} | "
                     f"{len(q['improved'])} | {len(q['regressed'])} |")
    lines.extend(('', '### Earlier 32-request benchmarks', '',
                  'The single 206.14 tok/s result used 32 concurrent requests. These historical runs used different output '
                  'lengths and host conditions. The eight-request pairs above hold the workload fixed.', '',
                  '| Runtime | Output/request | Actual context/request | Accepted | Primed tok/s | Initial fill | Tok/s with fill | Quality |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'))
    for row in data['historical_32_slot']:
        label = row['cohort'].removeprefix('historical-').title() + ' ' + row['variant']
        lines.append(f"| {label} | {row['output_per_request']:,} | {context([row])} | {row['accepted']:,} | "
                     f"{row['primed_tps']:.2f} | {row['prefix_fill_s']:.2f} s | {row['tps_including_fill']:.2f} | {score_text(row)} |")
    return '\n'.join(lines)


def main():
    readme = ROOT / 'README.md'
    data = json.loads((ROOT / 'results/measurements.json').read_text(encoding='utf-8'))
    report = readme.read_text(encoding='utf-8')
    before, separator, tail = report.partition(ANCHOR)
    _, terminator, after = tail.partition(END)
    if not (separator and terminator):
        raise ValueError('README result markers are missing')
    readme.write_text(before + ANCHOR + '\n\n' + render(data) + '\n\n' + END + after, encoding='utf-8')


if __name__ == '__main__':
    main()
