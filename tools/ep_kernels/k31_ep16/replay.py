# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rebuild historical K3.1 overlays or standalone benchmarks without running them."""

import argparse
import hashlib
import ipaddress
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
META = json.loads((ROOT / "manifest.json").read_text())
WIRE = "distributed/k31_wide.py"
PD_SOURCE = "distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py"


def verify(path: Path, digest: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def apply_patch(directory: Path, patch: Path, digest: str) -> None:
    verify(patch, digest)
    # A caller may have set GIT_DIR or chosen a TMPDIR inside a checkout.
    env = dict(os.environ)
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(name, None)
    env["GIT_CEILING_DIRECTORIES"] = str(directory.parent)
    subprocess.run(["git", "apply", str(patch)], cwd=directory, env=env, check=True)


def apply_local(directory: Path, name: str) -> None:
    apply_patch(directory, ROOT / name, META["patch_sha256"][name])


def check_tree(package: Path, expected: dict[str, str]) -> None:
    found = {str(p.relative_to(package)) for p in package.rglob("*") if p.is_file()}
    if found != set(expected):
        raise ValueError(f"Unexpected file set: {found ^ set(expected)}")
    for key, digest in expected.items():
        verify(package / key, digest)


def build_probes(scratch: Path, package: Path) -> None:
    apply_local(scratch, "probes/probe.patch")
    for name in META["probe_hashes"]:
        if name != "probe.py":
            shutil.copyfile(package / "probe.py", package / name)
            apply_local(scratch, f"probes/{Path(name).stem}.patch")
    check_tree(package, META["probe_hashes"])


def build_overlay(
    scratch: Path,
    package: Path,
    profile: str,
    header: Path,
    hosts: list[str] | None,
) -> None:
    expected = META["template_hashes"][profile].copy()
    if WIRE in expected:
        if hosts is None or len(hosts) != 2 or len(set(hosts)) != 2:
            raise ValueError("Provide two different IPv4 addresses in EP rank order")
        hosts = [str(ipaddress.IPv4Address(host)) for host in hosts]
    for key in expected:
        if key in META["source_hashes"]:
            src = REPO / "vllm" / key
            (package / key).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, package / key)
            if key == PD_SOURCE:
                # Historical overlays predate the optional PD polling hook.
                apply_local(scratch, "patches/before_kv_polling.patch")
            verify(package / key, META["source_hashes"][key])
    for name in META["profiles"][profile]:
        apply_local(scratch, f"patches/{name}.patch")

    dg = META["deepgemm"]
    verify(header, dg["before"])
    patched = package / dg["header"]
    patched.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(header, patched)
    apply_patch(
        package / "third_party",
        REPO / "cmake/patches/deepgemm_mega_moe_replay_reset.patch",
        META["graph_patch_sha256"],
    )
    expected[dg["header"]] = dg["after"]
    check_tree(package, expected)

    if WIRE in expected and hosts is not None:
        path = package / WIRE
        text = path.read_text()
        for index, host in enumerate(hosts):
            marker = f"__K31_HOST{index}__"
            if marker not in text:
                raise ValueError(f"Missing rank marker {index}")
            text = text.replace(marker, host)
        path.write_text(text)


def rebuild(
    profile: str, destination: Path, header: Path | None, hosts: list[str] | None
) -> None:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        package = scratch / "vllm"
        package.mkdir()
        if profile == "probes":
            build_probes(scratch, package)
        elif header is None:
            raise ValueError("A fixed-cost DeepGEMM header is required")
        else:
            build_overlay(scratch, package, profile, header, hosts)
        for path in package.rglob("*.py"):
            compile(path.read_text(), str(path), "exec")
        shutil.copytree(package, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=[*META["profiles"], "probes"])
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--header", type=Path)
    parser.add_argument("--hosts", nargs=2)
    args = parser.parse_args()
    rebuild(args.profile, args.destination, args.header, args.hosts)
