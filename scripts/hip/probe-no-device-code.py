#!/usr/bin/env python3

import json
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path


def find_no_device_code_kernels(ir):
    error_strings = set(re.findall(r'^(@[\w.$-]+) = .*has no device code compatible with HIP arch', ir, re.MULTILINE))
    kernels = set()
    stubs = set()
    for name, body in re.findall(r'^define\b[^\n]*\bamdgpu_kernel\b[^\n]*@([\w.$-]+)\([^\n]*\{(.*?)^\}', ir, re.MULTILINE | re.DOTALL):
        kernels.add(name)
        if re.search(r'^\s*ret\b', body, re.MULTILINE):
            continue
        calls_stub = re.search(r'\bcall\b[^\n]*@_ZL14no_device_code', body)
        has_error = bool(error_strings.intersection(re.findall(r'@[\w.$-]+', body)))
        has_trap = bool(re.search(r'\bcall\b[^\n]*@(?:llvm\.trap|abort|__ockl_abort|llvm\.amdgcn\.s\.trap)\(', body))
        if calls_stub or (has_error and has_trap):
            stubs.add(name)
    return kernels, stubs


def scan(directory, llvm):
    kernels = set()
    real = set()
    files = sorted(directory.rglob('*-hip-amdgcn-*.bc'))
    if not files:
        raise RuntimeError(f'No device bitcode found in {directory}')
    for file in files:
        print(f'Bitcode: {file}', flush=True)
        ir = subprocess.check_output([str(llvm / 'llvm-dis'), str(file), '-o', '-'], text=True)
        names, stubs = find_no_device_code_kernels(ir)
        kernels.update(names)
        real.update(names - stubs)
        print(f'Found {len(names)} kernels, {len(stubs)} stub candidates', flush=True)
        for name in sorted(names):
            print(f'{"STUB" if name in stubs else "REAL/UNKNOWN"} {name}')
        if not stubs:
            for line in ir.splitlines():
                if any(marker in line for marker in ('no_device_code', 'trap', 'abort', 'has no device code', '__ockl_printf')):
                    print(line[:500])
    return kernels, kernels - real


def probe(llvm):
    common = Path('ggml/src/ggml-cuda/common.cuh').read_text()
    helper = common[common.index('[[noreturn]]\nstatic __device__ void no_device_code('):common.index('\n#ifdef __CUDA_ARCH__\n#define NO_DEVICE_CODE')]
    vendor = Path('ggml/src/ggml-cuda/vendors/hip.h').read_text()
    trap = next(line for line in vendor.splitlines() if line.startswith('#define __trap()'))
    source = '#include <hip/hip_runtime.h>\n#define GGML_USE_HIP\n#define GGML_UNUSED(x) (void)(x)\n' + trap + '\n' + helper + r'''
#define NO_DEVICE_CODE no_device_code(__FILE__, __LINE__, __FUNCTION__, 908, "")
extern "C" __global__ void stub(float * out) { (void)out; NO_DEVICE_CODE; }
extern "C" __global__ void small_real(float * out) { *out = 1.0f; }
extern "C" __global__ void conditional_error(float * out, int fail) {
    if (fail) { NO_DEVICE_CODE; }
    *out = 2.0f;
}
extern "C" __global__ void unrelated_trap() { __trap(); }
extern "C" __global__ void conditional_trap(float * out, int fail) {
    if (fail) { __trap(); }
    *out = 3.0f;
}
'''
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / 'probe.hip').write_text(source)
        subprocess.run([str(llvm / 'clang'), '-x', 'hip', '--offload-arch=gfx908', '-O3', '-c', 'probe.hip', '-o', 'probe.o',
                        '--save-temps', '-Rpass-analysis=kernel-resource-usage', '-Xarch_device', '-fsave-optimization-record=yaml',
                        '-Xarch_device', '-foptimization-record-passes=kernel-resource-usage'], cwd=path, check=True)
        kernels, stubs = scan(path, llvm)
        expected = {'stub', 'small_real', 'conditional_error', 'unrelated_trap', 'conditional_trap'}
        if not expected <= kernels or stubs != {'stub'}:
            raise RuntimeError(f'Probe mismatch: kernels={kernels}, stubs={stubs}')
        print('PASS: all five probe cases classified correctly')
        for binary in sorted(path.rglob('*-hip-amdgcn-*.out')):
            output = subprocess.check_output(['/usr/bin/llvm-nm', '--defined-only', '--format=posix', '--print-size', '--radix=d', str(binary)], text=True)
            sizes = {parts[0]: int(parts[3]) for line in output.splitlines() if len(parts := line.split()) == 4 and parts[1] in 'TtWw' and parts[3].isdigit()}
            for name in sorted(expected):
                if name not in sizes or sizes[name] <= 0:
                    raise RuntimeError(f'Missing probe code size for {name}')
                print(f'PROBE SIZE: {name} {sizes[name]} B, {"stub" if name in stubs else "non-stub"}')


def real(llvm):
    commands = json.loads(Path('build/compile_commands.json').read_text())
    filenames = ('fattn-vec-instance-f16-f16.cu', 'scale.cu')
    for filename in filenames:
        entries = [entry for entry in commands if Path(entry['file']).name == filename and 'ggml-hip' in entry['command']]
        if len(entries) != 1:
            raise RuntimeError(f'Expected one HIP compile command for {filename}, got {len(entries)}')
        entry = entries[0]
        args = shlex.split(entry['command'])
        output = Path(args[args.index('-o') + 1])
        (Path(entry['directory']) / output).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(args, cwd=entry['directory'], check=True)
    kernels, stubs = scan(Path('build'), llvm)
    expected = {name for name in kernels if re.search(r'flash_attn_ext_vecILi64ELi\d+E.*?ELb1ELb[01]ELb[01]EE', name)}
    real_kernels = {name for name in kernels if 'flash_attn_ext_vec' in name and name not in expected}
    scale = {name for name in kernels if 'scale' in name}
    if not expected or not real_kernels or not scale or stubs != expected:
        raise RuntimeError(f'Real kernel mismatch: expected={expected}, classified={stubs}, real={len(real_kernels)}, scale={len(scale)}')
    print(f'PASS: {len(expected)} actual Flash Attention stubs, {len(real_kernels)} actual Flash Attention kernels and {len(scale)} scale kernels')


if __name__ == '__main__':
    {'probe': probe, 'real': real}[sys.argv[1]](Path(sys.argv[2]))
