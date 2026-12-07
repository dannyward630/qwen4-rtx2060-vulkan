"""Build either RTX 2060 benchmark runtime from the pinned llama.cpp source."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
REVISION = '59b716523f1ba73be12a9f0f51eb4c072b7fa523'
UPSTREAM = 'https://github.com/ggml-org/llama.cpp.git'


def run(*args, cwd=None):
    subprocess.run([str(arg) for arg in args], cwd=cwd, check=True)


def shaders(source):
    sdk_bin = Path(os.environ['VULKAN_SDK']) / 'Bin'
    out = source / 'ggml/src/ggml-vulkan/qwen-gdn-f16-spv.hpp'
    shader = ROOT / 'patches/gated-delta-net-f16-state.comp'
    arrays = ['#pragma once']
    for variant, subgroup, clustered in (('cluster', 1, 1), ('warp', 1, 0), ('shared', 0, 0)):
        spv = out.with_name(f'qwen-gdn-f16-{variant}.spv')
        run(sdk_bin / 'glslc.exe', '--target-env=vulkan1.2', '-O', '-DFLOAT_TYPE=float',
            f'-DUSE_SUBGROUP_ADD={subgroup}', f'-DUSE_SUBGROUP_CLUSTERED={clustered}', shader, '-o', spv)
        run(sdk_bin / 'spirv-val.exe', '--target-env', 'vulkan1.2', spv)
        data = spv.read_bytes()
        spv.unlink()
        lines = [', '.join(f'0x{byte:02x}' for byte in data[i:i + 16]) for i in range(0, len(data), 16)]
        arrays.append(f'static const unsigned char qwen_gdn_f16_{variant}[] = {{\n' + ',\n'.join(lines) + '\n};')
    out.write_text('\n'.join(arrays) + '\n', encoding='ascii')


def checked_release(directory):
    fingerprints = json.loads((ROOT / 'results/setup.json').read_text(encoding='utf-8'))
    expected = fingerprints['engine']['component_sha256']['upstream_release']
    for name, digest in expected.items():
        with (directory / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError(f'{name} does not match the pinned upstream release')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('before', 'after'))
    parser.add_argument('--work-dir', type=Path, default=ROOT / 'work')
    parser.add_argument('--local-upstream', type=Path,
                        help='Optional local llama.cpp repo that already contains the pinned commit')
    parser.add_argument('--base-runtime', type=Path, help='Extracted upstream b12973 Windows x64 Vulkan runtime')
    parser.add_argument('--stage-only', action='store_true')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    work = (args.work_dir / args.variant).resolve()
    source, build = work / 'llama.cpp', work / 'build'
    work.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        if args.local_upstream:
            run('git', 'clone', '--no-checkout', '--local', args.local_upstream.resolve(), source)
        else:
            run('git', 'init', source)
            run('git', 'fetch', '--depth=1', UPSTREAM, REVISION, cwd=source)
        run('git', 'checkout', '--detach', REVISION, cwd=source)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip()
    if head != REVISION:
        raise SystemExit(f'Unexpected upstream revision {head}')
    patches = [ROOT / 'patches/01-baseline-vulkan.patch']
    if args.variant == 'after':
        patches.append(ROOT / 'patches/02-direct-state-and-readback.patch')
    stamp = work / 'patch-set.sha256'
    expected = hashlib.sha256(b''.join(patch.read_bytes() for patch in patches)).hexdigest()
    if stamp.exists():
        if stamp.read_text(encoding='ascii') != expected:
            raise SystemExit('This work directory contains a different patch set. Choose a new --work-dir.')
    else:
        for patch in patches:
            run('git', 'apply', '--check', patch, cwd=source)
            run('git', 'apply', patch, cwd=source)
        stamp.write_text(expected, encoding='ascii')
    if args.variant == 'after':
        shaders(source)
    if args.stage_only:
        print(source)
        return
    if not shutil.which('cl.exe'):
        raise SystemExit('Run in an x64 Visual Studio Developer PowerShell')
    release = args.base_runtime.resolve() if args.base_runtime else None
    if release:
        checked_release(release)
    run('cmake', '-S', source, '-B', build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
        '-DBUILD_SHARED_LIBS=ON', '-DGGML_VULKAN=ON', '-DGGML_BACKEND_DL=ON', '-DGGML_NATIVE=OFF',
        '-DGGML_OPENMP=ON', '-DLLAMA_CURL=OFF', '-DLLAMA_OPENSSL=OFF', '-DLLAMA_BUILD_UI=OFF')
    targets = ('llama', 'ggml-vulkan') if release else ('llama-server',)
    run('cmake', '--build', build, '--target', *targets, '--parallel', args.jobs)
    if release:
        runtime = work / 'runtime'
        runtime.mkdir(exist_ok=True)
        for path in release.iterdir():
            if path.suffix in ('.dll', '.exe'):
                shutil.copy2(path, runtime / path.name)
        overlay = ['llama.dll', 'ggml-vulkan.dll']
        if args.variant == 'after':
            overlay.append('ggml-base.dll')
        for name in overlay:
            shutil.copy2(build / 'bin' / name, runtime / name)
    else:
        runtime = build / 'bin'
    print(runtime / 'llama-server.exe')



if __name__ == '__main__':
    main()
