"""Build context only. Pins are release inputs independently tracked in Git."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
REQUIRED = {'bin/mooncake_master', 'bin/mooncake_client', 'lib/libasio.so'}


def stage(deploy, deps, dest, release):
    core = json.loads((release / 'master-owner-elf.json').read_text())
    if set(core) != REQUIRED:
        raise ValueError('missing or unexpected core ELF')
    dep = dict(line.split('  ')[::-1] for line in (release / 'server-runtime-deps.sha256').read_text().splitlines())
    if set(dep) != {'libunwind.so.8', 'libgflags.so.2.2', 'libglog.so.0', 'libyaml-cpp.so.0.7', 'libjsoncpp.so.25'}:
        raise ValueError('unexpected private runtime dependencies')
    sources = {k:(deploy / k,v) for k,v in core.items()} | {'lib/'+k:(deps/k,v) for k,v in dep.items()}
    dest.mkdir()
    lines=[]
    for name,(src,sha) in sorted(sources.items()):
        target=dest/name
        target.parent.mkdir(exist_ok=True)
        if src.is_symlink() or not src.is_file(): raise ValueError(name)
        shutil.copyfile(src,target)
        with target.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=sha: raise ValueError('unverified ELF: '+name)
        target.chmod(0o755 if name.startswith('bin/') else 0o644)
        install='opt/mooncake/'+name if name.startswith('bin/') else 'opt/glm53-store-lib/'+target.name
        lines.append(f'{sha}  {install}')
    (dest/'SHA256SUMS').write_text(chr(10).join(lines)+chr(10))
    shutil.copyfile(release/'Dockerfile.store',dest/'Dockerfile')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('deploy','deps','destination'):p.add_argument(arg,type=Path)
    a=p.parse_args();stage(a.deploy,a.deps,a.destination,HERE)
