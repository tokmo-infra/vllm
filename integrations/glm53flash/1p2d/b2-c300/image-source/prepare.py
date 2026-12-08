#!/usr/bin/env python3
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='new Docker build context')
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('frozen_overlay_check', PROFILE / 'check.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lock = mod.verify()
    hashes = load_manifest()
    hashes[STORE] = PATCH_SHA
    if digest(PROFILE / 'store-read-fallback' / 'scheduler.py') != PATCH_SHA:
        raise ValueError('frozen Store patch does not match')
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
    shutil.copyfile(REPO / STORE, args.destination / 'store_scheduler.py')
    shutil.copyfile(HERE / 'activate.py', payload / 'activate.py')
    shutil.copyfile(HERE / 'Dockerfile', args.destination / 'Dockerfile')
    (payload / 'lock.json').write_text(json.dumps({
        'base': lock['engine_image_id'], 'roles': lock['roles'], 'package': hashes,
    }, sort_keys=True, indent=2) + '\n')
    print(f'Git package verified ({len(hashes)} files); P={len(lock["roles"]["p"])} '
          f'D={len(lock["roles"]["d"])} overlays')


if __name__ == '__main__':
    main()
