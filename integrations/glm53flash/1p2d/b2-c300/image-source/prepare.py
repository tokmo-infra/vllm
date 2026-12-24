#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Verify the Git package tree and assemble the exact release Docker context."""
import argparse
import hashlib
import importlib.util
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROFILE = HERE.parent
REPO = PROFILE.parents[3]
STORE = 'vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/scheduler.py'
PATCH_SHA = '4a407b19617339ba321f547166e579daa5ba5db239fcd706545ef225d607af49'
LIFECYCLE = PROFILE / 'store-lifecycle'
CONNECTOR = 'vllm/distributed/kv_transfer/kv_connector/v1/'
STORE_ROOT = CONNECTOR + 'mooncake_store/'
MOE = 'vllm/model_executor/layers/fused_moe/'
NEW_MODULES = {MOE + 'glm53_replicas.py', MOE + 'glm53_moelab.py'}
GPU_WORKER = 'vllm/v1/worker/gpu_worker.py'
# Preserve the image's installed list in layer order. gpu_worker is locked
# in package only; P replaces it with its frozen overlay before import.
APPENDED = (
    MOE + 'glm53_replicas.py',
    MOE + 'prepare_finalize/naive_dp_ep.py',
    MOE + 'glm53_moelab.py',
    'vllm/v1/worker/gpu/spec_decode/dflash/speculator.py',
)
COMMON_CHANGES = frozenset({
    GPU_WORKER, *APPENDED,
    'vllm/model_executor/kernels/linear/nvfp4/flashinfer.py',
    'vllm/model_executor/layers/fused_moe/experts/flashinfer_cutlass_moe.py',
    'vllm/model_executor/layers/fused_moe/glm53_nvfp4.py',
    'vllm/models/kimi_k3/nvidia/ops/recoverssm.py',
    'vllm/config/vllm.py',
    'vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py',
    'vllm/v1/attention/backends/mla/indexer.py',
    'vllm/v1/worker/gpu/model_runner.py',
    'vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py',
    'vllm/v1/worker/gpu/spec_decode/adaptive_verification.py',
    'vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/coordinator.py',
    'vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/data.py',
    CONNECTOR + 'base.py', CONNECTOR + 'multi_connector.py',
    STORE_ROOT + 'connector.py', STORE_ROOT + 'scheduler.py',
    STORE_ROOT + 'store_service.py', STORE_ROOT + 'worker.py',
    'vllm/v1/core/sched/scheduler.py',
    # The serving image also carries the pinned GLM chat segment cache.
    'vllm/envs.py', 'vllm/renderers/hf.py', 'vllm/renderers/online_renderer.py',
    'vllm/renderers/params.py', 'vllm/tokenizers/glm53_native_cache.py',
    'vllm/tokenizers/glm53_segment_cache_core.py',
})
P_CHANGES = frozenset({STORE_ROOT + 'worker.py', 'vllm/v1/core/sched/scheduler.py'})


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_manifest():
    hashes = {}
    for line in (HERE / 'upstream-image-package.sha256').read_text().splitlines():
        sha, path = line.split('  ', 1)
        if not re.fullmatch('[a-f0-9]{64}', sha) or path in hashes:
            raise ValueError(f'invalid manifest entry: {path}')
        parts = Path(path).parts
        if parts[0] != 'vllm' or '..' in parts or Path(path).as_posix() != path:
            raise ValueError(f'invalid package name: {path}')
        hashes[path] = sha
    if len(hashes) != 6629 or hashes[STORE] == PATCH_SHA:
        raise ValueError('invalid baseline package manifest')
    return hashes


def load_base_native():
    native = {}
    for line in (HERE / 'upstream-image-native.sha256').read_text().splitlines():
        sha, name = line.split('  ', 1)
        parts = Path(name).parts
        if (not re.fullmatch('[0-9a-f]{64}', sha) or not parts or parts[0] != 'vllm'
                or '..' in parts or name in native or Path(name).as_posix() != name):
            raise ValueError('invalid base native manifest')
        native[name] = sha
    if len(native) != 14 or native.keys() & load_manifest().keys():
        raise ValueError('wrong base native inventory')
    return native


def load_lifecycle():
    manifest = json.loads((LIFECYCLE / 'source-lock.json').read_text())
    if set(manifest) != {'common', 'p'}:
        raise ValueError('invalid lifecycle source lock')
    for field, allowed in (('common', COMMON_CHANGES), ('p', P_CHANGES)):
        if set(manifest[field]) != allowed or any(
            not re.fullmatch('[a-f0-9]{64}', sha) for sha in manifest[field].values()
        ):
            raise ValueError(f'invalid lifecycle lock: {field}')
    return manifest


NATIVE = {'_store.abi3.so', 'engine.abi3.so', 'libasio.so'}


def stage_cuda(destination):
    root = LIFECYCLE / 'wide1224'
    pins = json.loads((root / 'cuda-lock.json').read_text())
    sources = {p.relative_to(root).as_posix() for p in root.rglob('*')
               if p.suffix in ('.cu', '.cuh')}
    if len(pins) != 10 or sources != pins.keys():
        raise ValueError('unexpected wide1224 CUDA inventory')
    for name, sha in pins.items():
        src = root / name
        target = destination / 'cuda' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        if src.is_symlink() or digest(target) != sha:
            raise ValueError(f'wide1224 CUDA source drift: {name}')
    shutil.copyfile(root / 'build.sh', destination / 'build.sh')


def native_inputs(directory):
    # Pins come from the release checkout, not the artifact directory.
    pins = json.loads((LIFECYCLE / 'native-lock.json').read_text())
    if set(pins) != NATIVE or not all(isinstance(v, str) and re.fullmatch('[0-9a-f]{64}', v) for v in pins.values()):
        raise ValueError('invalid release native lock')
    if directory.is_symlink() or {p.name for p in directory.iterdir()} != NATIVE:
        raise ValueError('unexpected native directory contents')
    for name, sha in pins.items():
        src = directory / name
        if not src.is_file() or src.is_symlink() or digest(src) != sha:
            raise ValueError(f'native artifact mismatch: {name}')
        with src.open('rb') as stream:
            h = stream.read(20)
        if h[:6] != bytes.fromhex('7f454c460201') or h[16:20] != bytes.fromhex('03003e00'):
            raise ValueError(f'not an x86_64 ELF shared object: {name}')
    return pins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='new Docker build context')
    parser.add_argument('--lifecycle-qa', action='store_true',
                        help='stage the offline lifecycle candidate, not a release')
    parser.add_argument('--lifecycle-native', type=Path, metavar='DIRECTORY',
                        help='assemble serving context using exactly the pinned native ELFs')
    args = parser.parse_args()
    if args.lifecycle_native is None and not args.lifecycle_qa:
        parser.error('supply --lifecycle-native DIRECTORY for serving or --lifecycle-qa for offline checks')
    if args.lifecycle_native and args.lifecycle_qa:
        parser.error('choose either offline QA or native serving')
    pins = native_inputs(args.lifecycle_native) if args.lifecycle_native else None
    lifecycle = args.lifecycle_qa or pins is not None
    spec = importlib.util.spec_from_file_location('frozen_overlay_check', PROFILE / 'check.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lock = mod.verify()
    hashes = load_manifest()
    hashes[STORE] = PATCH_SHA
    if digest(PROFILE / 'store-read-fallback' / 'scheduler.py') != PATCH_SHA:
        raise ValueError('frozen Store patch does not match')
    common, role_updates = {STORE: PATCH_SHA}, {}
    if lifecycle:
        candidate = load_lifecycle()
        common, role_updates = candidate['common'], candidate['p']
        if common.keys() - hashes.keys() != NEW_MODULES:
            raise ValueError('lifecycle source outside base manifest')
        p_shadows = role_updates.keys() | {GPU_WORKER}
        if (common.keys() & lock['roles']['p'].keys()) != p_shadows or (
            common.keys() & lock['roles']['d'].keys()
        ):
            raise ValueError('lifecycle candidate shadows a frozen role')
        for name, expected in role_updates.items():
            src = LIFECYCLE / 'p-overlays' / name
            if not src.is_file() or src.is_symlink() or digest(src) != expected:
                raise ValueError(f'lifecycle P overlay drift: {name}')
        hashes.update(common)
    for name, expected in hashes.items():
        src = REPO / name
        if not src.is_file() or src.is_symlink() or digest(src) != expected:
            raise ValueError(f'Git package drift: {name}')

    for role, entries in lock['roles'].items():
        if STORE in entries:
            raise ValueError(f'{role} shadows the Store scheduler fix')
    args.destination.mkdir()
    payload = args.destination / 'release'
    payload.mkdir()
    shutil.copytree(PROFILE / 'overlays', payload / 'overlays')
    if lifecycle:
        for name in common:
            target = args.destination / 'package' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / name, target)
        for name in role_updates:
            shutil.copyfile(LIFECYCLE / 'p-overlays' / name, payload / 'overlays' / name)
        lock['roles']['p'].update(role_updates)
    else:
        shutil.copyfile(REPO / STORE, args.destination / 'store_scheduler.py')
    shutil.copyfile(HERE / 'activate.py', payload / 'activate.py')
    dockerfile = LIFECYCLE / 'Dockerfile.qa' if args.lifecycle_qa else HERE / 'Dockerfile'
    if pins is not None:
        dockerfile = LIFECYCLE / 'Dockerfile.native'
        kernel = LIFECYCLE / 'local_sm120.cu'
        if digest(kernel) != 'd9d85a6babe248471413214c6d93e131e09725556fae0797ccf58d53b4617e1f':
            raise ValueError('GLM SM120 kernel source drift')
        shutil.copyfile(kernel, payload / kernel.name)
        stage_cuda(args.destination)
        native_dest = args.destination / 'native'
        native_dest.mkdir()
        for name, sha in pins.items():
            dest = native_dest / name
            shutil.copyfile(args.lifecycle_native / name, dest)
            if digest(dest) != sha:
                raise ValueError(f'native artifact changed during copy: {name}')
    shutil.copyfile(dockerfile, args.destination / 'Dockerfile')
    (payload / 'lock.json').write_text(json.dumps({
        'base': lock['engine_image_id'], 'roles': lock['roles'], 'package': hashes,
        'installed': sorted(common.keys() - {GPU_WORKER, *APPENDED}) + list(APPENDED),
        'offline_qa_only': args.lifecycle_qa,
        **({'native': pins, 'base_native': load_base_native()} if pins is not None else {}),
    }, sort_keys=True))
    print(f'Git package verified ({len(hashes)} files); P={len(lock["roles"]["p"])} '
          f'D={len(lock["roles"]["d"])} overlays')


if __name__ == '__main__':
    main()
