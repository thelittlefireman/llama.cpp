#!/usr/bin/env python3

import csv
import re
import runpy
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml


def main():
    directory = Path(sys.argv[1])
    llvm = Path(sys.argv[2])
    probe = runpy.run_path(str(Path(__file__).with_name('probe-no-device-code.py')))
    metrics = runpy.run_path(str(Path(__file__).with_name('gcn-cdna-metrics.py')))
    remark_names = metrics['REMARK_NAMES']
    loader = metrics['RemarkLoader']
    classify = probe['find_no_device_code_kernels']
    records = defaultdict(set)
    yaml_files = sorted(directory.rglob('*.opt.yaml'))
    for file in yaml_files:
        unit = file.name.removesuffix('.opt.yaml')
        with file.open() as f:
            for remark in yaml.load_all(f, Loader=loader):
                if isinstance(remark, dict) and remark.get('Pass') == 'kernel-resource-usage' and remark.get('Name') in remark_names:
                    name = remark.get('Function')
                    if isinstance(name, str) and name:
                        records[unit].add(name)
    if not records:
        raise RuntimeError('No HIP kernel resource records found')

    binaries = sorted(directory.rglob('*-hip-amdgcn-*.out'))
    if not binaries:
        raise RuntimeError('No HIP device binaries found')
    yaml_names = set().union(*records.values())
    occurrences = defaultdict(list)
    covered = defaultdict(set)
    unmatched = []
    with open('small-kernel-ir.txt', 'w') as ir_log, open('kernel-size-occurrences.tsv', 'w') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(('unit', 'symbol', 'bytes', 'classification', 'has_store', 'has_branch', 'binary'))
        for binary in binaries:
            unit = binary.name.split('-hip-amdgcn-', 1)[0]
            bc = binary.with_suffix('.bc')
            sizes = {}
            output = subprocess.check_output(['/usr/bin/llvm-nm', '--defined-only', '--format=posix', '--print-size', '--radix=d', str(binary)], text=True)
            for line in output.splitlines():
                parts = line.split()
                if len(parts) == 4 and parts[1] in 'TtWw' and parts[3].isdigit() and int(parts[3]) > 0:
                    sizes[parts[0]] = max(sizes.get(parts[0], 0), int(parts[3]))
            if not sizes:
                raise RuntimeError(f'No code symbols found in {binary}')
            names, stubs, bodies = set(), set(), {}
            if bc.is_file():
                ir = subprocess.check_output([str(llvm / 'llvm-dis'), str(bc), '-o', '-'], text=True)
                names, stubs = classify(ir)
                bodies = dict(re.findall(r'^define\b[^\n]*\bamdgpu_kernel\b[^\n]*@([\w.$-]+)\([^\n]*\{(.*?)^\}', ir, re.MULTILINE | re.DOTALL))
            else:
                unmatched.append(str(binary))
            for name in sorted(sizes.keys() & (names | yaml_names)):
                size = sizes[name]
                body = bodies.get(name, '')
                has_store = bool(re.search(r'\b(?:store|atomicrmw|cmpxchg)\b', body))
                has_branch = bool(re.search(r'^\s*(?:br|switch|indirectbr|invoke|callbr)\b', body, re.MULTILINE))
                if name in stubs:
                    kind = 'stub_candidate'
                elif re.search(r'^\s*ret\b', body, re.MULTILINE):
                    kind = 'normal_return'
                else:
                    kind = 'unknown'
                if name in records.get(unit, set()) and name in names:
                    covered[unit].add(name)
                occurrences[name].append((size, kind, has_store, has_branch))
                writer.writerow((unit, name, size, kind, int(has_store), int(has_branch), str(binary)))
                if size < 512 or name in stubs:
                    ir_log.write(f'\n; {binary} | {name} | {size} bytes | {kind}\n{body}\n')

    missing_sizes = yaml_names - occurrences.keys()
    missing_coverage = [(unit, name) for unit, names in records.items() for name in names - covered[unit]]
    summary = []
    for name in sorted(yaml_names & occurrences.keys()):
        data = occurrences[name]
        kinds = {row[1] for row in data}
        kind = 'stub_candidate' if kinds == {'stub_candidate'} else 'normal_return' if 'normal_return' in kinds else 'unknown'
        if any(row[1] == 'stub_candidate' and (row[2] or row[3]) for row in data):
            kind = 'ambiguous'
        summary.append((name, min(row[0] for row in data), max(row[0] for row in data), kind, len(data)))
    with open('kernel-sizes.tsv', 'w') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(('symbol', 'min_bytes', 'max_bytes', 'classification', 'occurrences'))
        writer.writerows(sorted(summary, key=lambda row: (row[2], row[0])))

    print('# gfx908 kernel size measurements')
    print(f'\nDevice binaries: {len(binaries)}; YAML files: {len(yaml_files)}; unique YAML symbols: {len(yaml_names)}')
    print(f'\nMissing bitcode pairs: {len(unmatched)}; missing symbol sizes: {len(missing_sizes)}; unmatched YAML symbol/unit pairs: {len(missing_coverage)}')
    for item in unmatched[:20]:
        print(f'\nMissing bitcode: {item}')
    for name in sorted(missing_sizes)[:20]:
        print(f'\nMissing size: {name}')
    for unit, name in sorted(missing_coverage)[:20]:
        print(f'\nMissing coverage: {unit}: {name}')
    print('\nClassification is diagnostic only; candidates require IR inspection. The maximum size per symbol matches the existing filter.')
    for kind in ('stub_candidate', 'normal_return', 'unknown', 'ambiguous'):
        values = [row[2] for row in summary if row[3] == kind]
        if values:
            print(f'\n{kind}: {len(values)}, min={min(values)} B, max={max(values)} B')
    print('\n| Strict threshold (bytes) | Stub candidates excluded | Normal-return kernels excluded | Unknown/ambiguous excluded |')
    print('|---:|---:|---:|---:|')
    thresholds = (16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512)
    for threshold in thresholds:
        counts = Counter(row[3] for row in summary if row[2] < threshold)
        print(f'| {threshold} | {counts["stub_candidate"]} | {counts["normal_return"]} | {counts["unknown"] + counts["ambiguous"]} |')
    print('\nSmallest non-stub/uncertain kernels:')
    for name, low, high, kind, count in sorted(summary, key=lambda row: (row[2], row[0])):
        if high >= 512:
            break
        if kind != 'stub_candidate':
            print(f'\n- {high} B ({kind}, {count} occurrences): {name}')
    print('\nFull per-symbol sizes, per-occurrence sizes and small-kernel IR are in the artifact.')


if __name__ == '__main__':
    main()
