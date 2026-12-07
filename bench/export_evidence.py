"""Export numeric benchmark evidence from the original lab harness."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import re

TIMINGS = ('cache_n', 'prompt_n', 'prompt_ms', 'prompt_per_token_ms', 'prompt_per_second',
           'predicted_n', 'predicted_ms', 'predicted_per_token_ms', 'predicted_per_second')
LOG_EVENTS = (
    r"initializing, n_slots = \d+, n_ctx_slot = \d+, kv_unified = '(?:true|false)'",
    r'n_expert_used\s*=\s*\d+',
    r'offloaded \d+/\d+ layers to GPU',
    r'Vulkan0 (?:model|compute) buffer size =\s*\d+\.\d+ MiB',
    r'(?:prompt )?eval time\s*=\s*[\d.]+ ms /\s*\d+ tokens \(\s*[\d.]+ ms per token,\s*[\d.]+ tokens per second\)',
    r'cached n_tokens = \d+, memory_seq_rm \[\d+, end\)',
    r'stop processing: n_tokens = \d+, truncated = \d+',
    r'Qwen4 lab: (?:recurrent FP16 state (?:read|written) directly by Vulkan|'
    r'reused immutable greedy mask inputs|grouped greedy GPU readback|FP16 recurrent delta state|'
    r'batched greedy output graph|wide expert matvec batch=\d+)',
)
EVENT = re.compile('|'.join(f'(?:{pattern})' for pattern in LOG_EVENTS))
TIME = re.compile(r'^\d+\.\d\d\.\d{3}\.\d{3}')
HANDLE = re.compile(r'\bid\s+(\d+)\s+\|\s+task\s+(\d+)\s+\|')
SHA256 = re.compile(r'[a-f0-9]{64}\Z')


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, payload):
    path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def numeric(row, names):
    return {key: row[key] for key in names if type(row.get(key)) in (int, float) and math.isfinite(row[key])}


def sanitize_log(text):
    lines = ['Only allowlisted server events. The original timestamps are relative to server start.']
    for line in text.splitlines():
        if event := EVENT.search(line):
            at = TIME.match(line)
            handle = HANDLE.search(line)
            location = f' slot={handle[1]} task={handle[2]}' if handle else ''
            lines.append(f"{at[0] if at else '-'}{location} {event[0]}")
    return '\n'.join(lines) + '\n'


def run_row(lab, summary, variant, cohort, out):
    relative = PureWindowsPath(summary['log'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Expected lab-relative log path')
    log = lab.joinpath(*relative.parts)
    raw = load(log.with_name(f"repeat-{summary['repeat']}.json"))
    requests = []
    for row in raw['requests']:
        assert SHA256.fullmatch(row['prompt_sha256'])
        timings = numeric(row['timings'], TIMINGS)
        requests.append(dict(slot=row['id_slot'], prompt_sha256=row['prompt_sha256'],
                             completion_sha256=digest(row['completion_text']), timings=timings,
                             context_tokens=timings['cache_n'] + timings['prompt_n'] + timings['predicted_n'],
                             **numeric(row, ('request_start_s', 'request_end_s', 'ttft_s'))))
    quality = []
    for row in raw.get('quality') or []:
        assert SHA256.fullmatch(row['prompt_sha256'])
        assert re.fullmatch(r'[A-Za-z0-9 -]+', row['kind'])
        answer = row['observed']
        quality.append(dict(case=row['case'], kind=row['kind'], correct=bool(row['correct']),
                            prompt_sha256=row['prompt_sha256'], answer_sha256=digest(answer) if answer is not None else None,
                            **numeric(row, ('slot', 'prompt_tokens'))))
    total = sum(row['timings']['predicted_n'] for row in requests)
    assert total == raw['accepted'] == summary['accepted']
    assert len(requests) == summary['clients']
    assert all(row['timings']['predicted_n'] == summary['output_per_request'] for row in requests)
    wall, fill = raw['wall_s'], summary['prefix_priming']['wall_s']
    assert math.isclose(total / wall, summary['tps'])
    assert math.isclose(total / (wall + fill), summary['tps_with_prefix_priming'])
    host_samples = [numeric(row.get('windows_perf', {}), ('cpu_pct',)) for row in raw['telemetry']]
    peak_cpu = max((row['cpu_pct'] for row in host_samples if row), default=None)
    name = f"{cohort}-{variant}-{summary['repeat'] + 1}"
    safe_log = sanitize_log(log.read_text(encoding='utf-8', errors='replace'))
    (out / f'{name}.log').write_text(safe_log, encoding='utf-8')
    return dict(run=name, variant=variant, cohort=cohort, repeat=summary['repeat'] + 1, accepted=total,
                slots=summary['clients'], slot_capacity=summary['context_per_request'],
                output_per_request=summary['output_per_request'], primed_tps=total / wall,
                tps_including_fill=total / (wall + fill), wall_s=wall, prefix_fill_s=fill,
                peak_vram_mib=summary['max_vram_mib'], peak_cpu_pct=peak_cpu, requests=requests,
                prime_timings=[numeric(row, TIMINGS) for row in summary['prefix_priming']['slots']],
                quality=quality, log=f'{name}.log')


def quality_diff(before, after):
    left = {probe['prompt_sha256']: probe for probe in before['quality']}
    right = {probe['prompt_sha256']: probe for probe in after['quality']}
    assert left.keys() == right.keys()
    assert all(left[key]['kind'] == right[key]['kind'] for key in left)
    return dict(cases=len(left), before=sum(probe['correct'] for probe in left.values()),
                after=sum(probe['correct'] for probe in right.values()),
                improved=[right[key]['case'] for key in left if right[key]['correct'] and not left[key]['correct']],
                regressed=[right[key]['case'] for key in left if left[key]['correct'] and not right[key]['correct']],
                same_answer=sum(left[key]['answer_sha256'] == right[key]['answer_sha256'] for key in left))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--recovery', type=Path, help='Optional completed results.json for deferred arms')
    parser.add_argument('--allow-deferred-controls', action='store_true')
    args = parser.parse_args()
    lab, out = args.lab, args.output
    out.mkdir(parents=True, exist_ok=True)
    warm = lab / 'extension-warm-20261206'
    previous = lab / 'extension-200-20261206'
    records = load(warm / 'public-eight-paired-20261206/results.json')
    if records['stage'] != 'complete' or len(records['runs']) != 6:
        raise ValueError('The three eight-slot pairs must finish first')
    rows = {(row['arm'], row['repeat']): row for row in records['runs']}
    deferred = [key for key, row in rows.items() if not row.get('accepted')]
    if args.recovery:
        recovered = load(args.recovery)
        if recovered['stage'] != 'complete':
            raise ValueError('Recovery attempts are still running')
        for row in recovered['runs']:
            key = row['arm'], row['repeat']
            if key in deferred and row.get('accepted'):
                rows[key] = row
    missing = [key for key, row in rows.items() if not row.get('accepted')]
    if any(not (args.allow_deferred_controls and arm == 'warm8-before' and
                rows[arm, repeat].get('error') == 'RAM below 24 GiB') for arm, repeat in missing):
        raise ValueError('A requested measurement is missing')
    eight = [run_row(lab, row, row['arm'].removeprefix('warm8-'), 'eight', out)
             for row in rows.values() if row.get('accepted')]
    pairs = []
    for repeat in range(1, 4):
        if ('warm8-before', repeat - 1) in missing:
            continue
        before, = (row for row in eight if row['repeat'] == repeat and row['variant'] == 'before')
        after, = (row for row in eight if row['repeat'] == repeat and row['variant'] == 'after')
        for field in ('prompt_sha256', 'context_tokens'):
            assert [r[field] for r in before['requests']] == [r[field] for r in after['requests']]
        assert [r['timings']['cache_n'] for r in before['requests']] == [r['timings']['cache_n'] for r in after['requests']]
        pairs.append(dict(repeat=repeat, quality=quality_diff(before, after)))
    if not pairs:
        raise ValueError('At least one matched control is required')
    historical = []
    for root, folder, arm, variant, cohort in (
            (previous, 'dedicated-sweep', 'wide32-lean-dedicated', 'before', 'historical-short'),
            (warm, 'store-screen', 'warm32-direct-store', 'after', 'historical-short'),
            (previous, 'near-capacity-32', 'wide32-final-submit200', 'before', 'historical-long'),
            (warm, 'store-final', 'warm32-direct-store-final', 'after', 'historical-long')):
        row, = (item for item in load(root / folder / 'results.json')['runs'] if item['arm'] == arm)
        historical.append(run_row(lab, row, variant, cohort, out))
    grade = Counter()
    for pair in pairs:
        grade.update(before=pair['quality']['before'], after=pair['quality']['after'])
    status = 'reproduced' if all(row['primed_tps'] > 200 for row in eight if row['variant'] == 'after') else 'preliminary'
    save(out / 'measurements.json', dict(eight_slot_status=status, eight_slot=eight, eight_slot_pairs=pairs,
                                         total_quality=dict(grade), historical_32_slot=historical,
                                         deferred_starts=[dict(arm=arm, pair=repeat + 1, recovered=(arm, repeat) not in missing)
                                                          for arm, repeat in deferred]))
    print(status)


if __name__ == '__main__':
    main()
