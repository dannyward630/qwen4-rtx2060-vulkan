"""Replay the paired warmed-prefix benchmark using only synthetic and public inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import re
import secrets
import socket
import subprocess
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Thread
import time
from urllib.request import Request, build_opener, ProxyHandler

from quality_cases import held_out_probes, long_context_probes, open_probes, probes

ROOT = Path(__file__).resolve().parent
WORDS = ('map', 'stone', 'atlas', 'stream', 'leaf', 'trail', 'tape', 'window',
         'record', 'light', 'copper', 'thread')
COMMON_ENV = dict(GGML_VK_LAB_IQ2_DIRECT_LUT='1', GGML_VK_LAB_EXPERT_WARP='1',
                  GGML_VK_LAB_IQ1_DIRECT_LUT='1', GGML_VK_LAB_ROUTED_ROWS='16',
                  GGML_VK_LAB_PREFILL_SMALL_IQ1='1', GGML_QWEN4_F16_STATE='1',
                  GGML_QWEN4_BATCHED_GREEDY='1', GGML_VK_QWEN4_WIDE_MATVEC='1')
AFTER_ENV = dict(GGML_QWEN4_DIRECT_F16_GDN='1', GGML_QWEN4_DIRECT_F16_STORE='1',
                 GGML_QWEN4_PACKED_READBACK='1', GGML_QWEN4_CACHE_MASK='1')
MARKERS = ('Qwen4 lab: recurrent FP16 state read directly by Vulkan',
           'Qwen4 lab: recurrent FP16 state written directly by Vulkan',
           'Qwen4 lab: grouped greedy GPU readback',
           'Qwen4 lab: reused immutable greedy mask inputs')
OPENER = build_opener(ProxyHandler({}))


def server_flags(width, port):
    local = f'http://127.0.0.1:{port}'
    return ['--host', '127.0.0.1', '--port', str(port), '--alias', 'qwen4-35b-a3b-iq1-s',
            '--cors-origins', local, '--jinja', '--metrics', '-c', str(4096 * width), '-np', str(width),
            '-t', '4', '-tb', '4', '-b', '4096', '-ub', '64', '-ngl', '99', '-ot', 'per_layer_token_embd=CPU',
            '-ctk', 'q4_0', '-ctv', 'q4_0', '-fa', 'on', '--fit', 'off', '--no-webui', '--no-warmup',
            '--cache-ram', '0', '--ctx-checkpoints', '2', '--poll', '0', '--poll-batch', '0',
            '--load-mode', 'mmap', '--lazy-mode', 'on', '--threads-http', str(max(12, width + 4)),
            '--samplers', 'top_k', '--top-k', '1', '--backend-sampling', '--no-cache-idle-slots',
            '--log-verbosity', '4']


def open_request(port, key, path='/completion', *, timeout=240, **payload):
    body = json.dumps(payload).encode() if payload else None
    request = Request(f'http://127.0.0.1:{port}{path}', body,
                      {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'})
    return OPENER.open(request, timeout=timeout)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def gpu():
    fields = 'temperature.gpu,utilization.gpu,memory.used,memory.total'
    line = subprocess.check_output(['nvidia-smi', f'--query-gpu={fields}', '--format=csv,noheader,nounits'],
                                   text=True, timeout=5).splitlines()[0]
    temp, util, used, total = map(int, line.split(','))
    return dict(temperature_c=temp, utilization_percent=util, vram_used_mib=used, vram_total_mib=total)


@contextmanager
def lock():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateMutexW.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p)
    kernel.CreateMutexW.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    handle = kernel.CreateMutexW(None, True, r'Local\LemmaQwen4ThroughputSolver')
    exists = ctypes.get_last_error() == 183
    try:
        if not handle or exists:
            raise RuntimeError('Another benchmark controller holds the GPU lock')
        yield
    finally:
        if handle:
            kernel.CloseHandle(handle)


def above_normal(proc):
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    handle = kernel.OpenProcess(0x0200, False, proc.pid)
    try:
        if not handle or not kernel.SetPriorityClass(handle, 0x8000) or not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x8000):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        if handle:
            kernel.CloseHandle(handle)


def ready(proc, args, key):
    deadline = time.monotonic() + 150
    while time.monotonic() < deadline and proc.poll() is None:
        try:
            with open_request(args.port, key, '/health', timeout=2) as response:
                if json.load(response).get('status') == 'ok':
                    return
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError('Server never became healthy. See the local server log.')


def stream(args, key, prompt, length, slot=None):
    payload = dict(prompt=prompt, n_predict=length, temperature=0, ignore_eos=True, stream=True,
                   cache_prompt=slot is not None)
    if slot is not None:
        payload['id_slot'] = slot
    start = time.monotonic()
    first = None
    final = {}
    completion = hashlib.sha256()
    with open_request(args.port, key, **payload) as response:
        for line in response:
            if not line.startswith(b'data: '):
                continue
            item = line[6:].strip()
            if item == b'[DONE]':
                break
            update = json.loads(item)
            if piece := update.get('content'):
                completion.update(piece.encode())
                if first is None:
                    first = time.monotonic()
            if update.get('stop') or 'timings' in update:
                final = update
    timing = final.get('timings', {})
    if (timing.get('predicted_n') != length or final.get('truncated') or
            (slot is not None and final.get('id_slot') != slot)):
        raise ValueError('Incomplete or misrouted completion')
    return dict(slot=slot, accepted=length, prompt_tokens=timing['prompt_n'] + timing['cache_n'],
                cache_tokens=timing['cache_n'], ttft_s=first - start if first is not None else None,
                prompt_sha256=digest(prompt), completion_sha256=completion.hexdigest(), timings=timing)


def grade(args, key, cases):
    def check(index, slot, barrier):
        case = cases[index]
        exact = case.get('format') == 'exact-token'
        if exact:
            prompt = ('Answer with the exact value requested. Use one word, identifier, or integer. '
                      f"Do not add an explanation.\n{case['question']}\nAnswer:")
        else:
            choices = '\n'.join(f'{letter}. {choice}' for letter, choice in zip('ABCD', case['choices']))
            prompt = ('Choose the correct answer. Respond with only the letter A, B, C, or D.\n'
                      f"{case['question']}\n{choices}\nAnswer:")
        barrier.wait(timeout=30)
        with open_request(args.port, key, timeout=90, prompt=prompt, n_predict=8, temperature=0,
                          cache_prompt=False, id_slot=slot, ignore_eos=True) as response:
            reply = json.load(response)
        timings = reply['timings']
        if reply.get('truncated') or reply.get('id_slot') != slot or timings['predicted_n'] != 8:
            raise RuntimeError('Quality probe truncated or assigned to the wrong slot')
        match = re.match(r'^[`"\']?([A-Za-z0-9][A-Za-z0-9_-]*)' if exact else r'^([A-D])\b', reply['content'].strip())
        observed = match[1] if match else None
        correct = (observed is not None and observed.casefold() == case['answer'].casefold()
                   if exact else observed == case['answer'])
        return dict(case=index + 1, kind=case.get('kind', 'multiple-choice'), correct=correct,
                    prompt_sha256=digest(prompt), answer_sha256=digest(observed) if observed is not None else None,
                    prompt_tokens=timings['prompt_n'], slot=slot)

    rows = []
    with ThreadPoolExecutor(max_workers=args.slots) as pool:
        for offset in range(0, len(cases), args.slots):
            width = min(args.slots, len(cases) - offset)
            barrier = Barrier(width, timeout=30)
            pending = [pool.submit(check, offset + slot, slot, barrier) for slot in range(width)]
            rows.extend(job.result() for job in pending)
    return rows


def bench(args, key, repeat, cases, proc):
    def monitor():
        while not stop.is_set():
            try:
                telemetry.append(gpu())
                sample = telemetry[-1]
                if sample['temperature_c'] >= 84 or sample['vram_total_mib'] - sample['vram_used_mib'] < 256:
                    raise RuntimeError('GPU exceeded the temperature or memory guard')
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                failures.append(error)
                if proc.poll() is None:
                    proc.terminate()
                return
            stop.wait(1.5)

    width = args.slots
    warmup = ' '.join(random.Random(4312).choices(WORDS, k=928))
    prefixes = ['Analyze the following record.\n' + ' '.join(random.Random(1203 + repeat * width + slot)
                    .choices(WORDS, k=args.prefix_words)) + '\n' for slot in range(width)]

    def prime(slot):
        with open_request(args.port, key, timeout=180 if args.prefix_words > 928 else 90,
                          prompt=prefixes[slot], n_predict=1, temperature=0, cache_prompt=True,
                          id_slot=slot) as response:
            reply = json.load(response)
        if reply.get('id_slot') != slot or reply['timings']['prompt_n'] < args.prefix_words - 8:
            raise ValueError('Prefix priming missed the expected slot')
        return reply['timings']

    def generate(slot):
        suffix = 'Summarize the main patterns and explain each with examples.\nAnalysis:\n'
        start = time.monotonic()
        row = stream(args, key, prefixes[slot] + suffix, args.output_tokens, slot)
        row.update(request_start_s=start - start_wall, request_end_s=time.monotonic() - start_wall)
        if row['cache_tokens'] < args.prefix_words - 78:
            raise ValueError('Prefix cache was not reused')
        return row

    stop, telemetry, failures = Event(), [], []
    sampler = Thread(target=monitor, daemon=True)
    sampler.start()
    try:
        stream(args, key, 'Independent task -1. Write an extended technical analysis with examples based on this record:\n'
               + warmup + '\nAnalysis:\n', 24)
        start_fill = time.monotonic()
        with ThreadPoolExecutor(max_workers=width) as pool:
            cache_fill = list(pool.map(prime, range(width)))
        fill = time.monotonic() - start_fill
        start_wall = time.monotonic()
        with ThreadPoolExecutor(max_workers=width) as pool:
            requests = list(pool.map(generate, range(width)))
        wall = time.monotonic() - start_wall
    finally:
        stop.set()
        sampler.join(timeout=10)
        if failures:
            raise failures[0]
    accepted = sum(row['accepted'] for row in requests)
    return dict(repeat=repeat, slots=width, wall_s=wall, prefix_fill_s=fill, accepted=accepted,
                primed_tps=accepted / wall, tps_including_fill=accepted / (wall + fill), requests=requests,
                prime_timings=cache_fill, telemetry=telemetry, quality=grade(args, key, cases))


def run(args, variant, repeat, cases, work):
    for port in {args.port, 18473}:
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=0.4):
                raise RuntimeError(f'Benchmark requires port {port} to be idle')
        except OSError:
            pass
    snapshot = gpu()
    if snapshot['temperature_c'] >= 74 or snapshot['vram_used_mib'] > 3000 or snapshot['utilization_percent'] > 45:
        raise RuntimeError('Benchmark requires an idle GPU')
    env = {name: value for name, value in os.environ.items() if not name.startswith(('GGML_VK_', 'GGML_QWEN4_'))}
    env.update(COMMON_ENV)
    if variant == 'after':
        env.update(AFTER_ENV)
    key = secrets.token_urlsafe(32)
    keyfile = work / 'loopback.key'
    keyfile.write_text(key, encoding='ascii')
    save = args.results / f'{variant}-{repeat + 1}'
    log = save.with_suffix('.log')
    exe = getattr(args, variant)
    command = [str(exe), '-m', str(args.model), '--api-key-file', str(keyfile), *server_flags(args.slots, args.port)]
    with log.open('wb') as record:
        proc = subprocess.Popen(command, cwd=exe.parent, env=env, stdout=record, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            ready(proc, args, key)
            above_normal(proc)
            row = bench(args, key, repeat, cases, proc)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
            keyfile.unlink()
    text = log.read_text(encoding='utf-8', errors='replace')
    if f'n_slots = {args.slots}, n_ctx_slot = 4096' not in text or not re.search(r'n_expert_used\s*=\s*8\b', text):
        raise RuntimeError('Unexpected context allocation or active expert count')
    if variant == 'after' and (any(marker not in text for marker in MARKERS) or text.count(MARKERS[2]) < 2):
        raise RuntimeError('An optimized path was not exercised')
    row['variant'] = variant
    save.with_suffix('.json').write_text(json.dumps(row, indent=2) + '\n', encoding='utf-8')
    print(f"{variant} repeat {repeat + 1}: {row['primed_tps']:.2f} accepted tok/s", flush=True)
    time.sleep(6)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('before', 'after', 'model'):
        parser.add_argument('--' + name, required=True, type=lambda value: Path(value).resolve())
    parser.add_argument('--slots', type=int, default=8)
    parser.add_argument('--output-tokens', type=int, default=768)
    parser.add_argument('--prefix-words', type=int, default=928)
    parser.add_argument('--pairs', type=int, default=3)
    parser.add_argument('--port', type=int, default=18472)
    parser.add_argument('--results', type=Path, default=ROOT / 'local-runs')
    args = parser.parse_args()
    if min(args.slots, args.output_tokens, args.prefix_words, args.pairs) < 1 or args.prefix_words + args.output_tokens + 72 > 4096:
        parser.error('Use a positive workload that fits the 4,096-token slot')
    if not all(getattr(args, name).is_file() for name in ('before', 'after', 'model')):
        parser.error('Both llama-server executables and the first GGUF shard must exist')
    cases = [*read_json(ROOT / 'synthetic_cases.json'), *long_context_probes(), *held_out_probes(),
             *probes(), *read_json(ROOT / 'arc_sample.json'), *open_probes()]
    args.results.mkdir(parents=True, exist_ok=False)
    with lock(), TemporaryDirectory(prefix='qwen4-bench-') as directory:
        for repeat in range(args.pairs):
            order = ('before', 'after') if repeat % 2 == 0 else ('after', 'before')
            runs = [run(args, name, repeat, cases, Path(directory)) for name in order]
            fields = ('prompt_sha256', 'prompt_tokens', 'cache_tokens')
            if any(left[field] != right[field] for left, right in zip(*(row['requests'] for row in runs)) for field in fields):
                raise RuntimeError('The paired prompt or cache workloads diverged')


if __name__ == '__main__':
    main()
