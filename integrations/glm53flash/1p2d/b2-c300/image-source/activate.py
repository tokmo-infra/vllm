#!/usr/bin/env python3
"""Select the frozen P or D view before importing vLLM."""
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = Path('/usr/local/lib/python3.14/dist-packages')
STORE = 'vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/scheduler.py'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def unescape_mountinfo(text):
    return re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), text)


NATIVE_ROOT = Path('/opt/mooncake-abi3')


def verify_native(pins):
    if set(pins) != {'_store.abi3.so', 'engine.abi3.so', 'libasio.so'}:
        raise ValueError('incomplete native release lock')
    for name, sha in pins.items():
        for folder in (('mooncake', 'lib') if name == 'libasio.so' else ('mooncake',)):
            path = NATIVE_ROOT / folder / name
            if path.is_symlink() or digest(path) != sha:
                raise ValueError(f'native release drift: {path}')


def reject_overrides(native=False):
    roots = (SITE / 'vllm', SITE / 'flashinfer', HERE)
    if native:
        roots += (NATIVE_ROOT,)
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        path = Path(unescape_mountinfo(line.split()[4]))
        if path != Path('/') and any(
            root.is_relative_to(path) or path.is_relative_to(root) for root in roots
        ):
            raise ValueError(f'external mount shadows locked source: {path}')


def remove_bytecode(target):
    for cached in target.with_name('__pycache__').glob(f'{target.stem}.*.pyc'):
        cached.unlink()


def install(src, target):
    if not target.parent.resolve().is_relative_to(SITE):
        raise ValueError(f'overlay target escaped site-packages: {target}')
    if target.is_symlink():
        raise ValueError(f'overlay target is a symlink: {target}')
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(src.read_bytes())
            stream.flush()
            mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else 0o644
            os.chmod(temporary, mode)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    if target.suffix == '.py':
        remove_bytecode(target)


def main():
    role = os.environ.get('GLM53_C300_ROLE')
    args = sys.argv[1:]
    if role not in ('p', 'd') or not args or args[0] not in ('serve', '--verify-only'):
        raise SystemExit('set GLM53_C300_ROLE=p|d and pass serve ... or --verify-only')
    if args[0] == '--verify-only' and len(args) != 1:
        raise SystemExit('--verify-only takes no extra arguments')
    lock = json.loads((HERE / 'lock.json').read_text())
    reject_overrides(native='native' in lock)
    if 'native' in lock:
        verify_native(lock['native'])
    if lock.get('offline_qa_only') and args[0] != '--verify-only':
        raise ValueError('lifecycle QA image is not a serving release')
    entries = lock['roles'][role]
    for name, sha in entries.items():
        if digest(HERE / 'overlays' / name) != sha:
            raise ValueError(f'role overlay drift: {name}')
    common = lock.get('installed', [STORE])
    for name in common:
        sha = digest(SITE / name)
        if sha != lock['package'][name] and sha != entries.get(name):
            raise ValueError(f'expected common source not installed: {name}')
    # P/D are selected before the first import; these files never change during serving.
    for name, sha in entries.items():
        target = SITE / name
        if not target.exists() or digest(target) != sha:
            install(HERE / 'overlays' / name, target)
    for name in common:
        remove_bytecode(SITE / name)
    if args[0] == '--verify-only':
        expected = lock['package'] | entries
        for name, sha in expected.items():
            if digest(SITE / name) != sha:
                raise ValueError(f'installed source drift: {name}')
        print(f'ROLE_SOURCE_OK {role} {len(expected)}')
        return
    os.execv('/usr/local/bin/vllm', ['vllm', *args])


if __name__ == '__main__':
    main()
