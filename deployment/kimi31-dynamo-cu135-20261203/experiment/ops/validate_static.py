#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate the package without Docker, network access, or model execution."""

import argparse
import ast
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import launch  # noqa: E402


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def flags(args):
    result = {}
    i = 0
    while i < len(args):
        key = args[i]
        require(key.startswith("--"), f"Unexpected positional argument: {key}")
        value = True
        if i + 1 < len(args) and not args[i + 1].startswith("--"):
            i += 1
            value = args[i]
        require(key not in result, f"Duplicate argument: {key}")
        result[key] = value
        i += 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()
    original_bytes = (ROOT / "reference/model-config.json.txt").read_bytes()
    require(
        hashlib.sha256(original_bytes).hexdigest()
        == launch.MODELS["target_config_sha256"],
        "Control metadata source must match the engine model",
    )
    original = json.loads(original_bytes)
    control = json.loads((ROOT / "control-plane-model-config.json").read_text())
    require(
        original["model_type"] == "kimi_k31"
        and control == original | {"model_type": "kimi_k3"},
        "Only the control-plane tokenizer model-type alias may differ",
    )
    counts = {
        "json_files": 0,
        "python_files": 0,
        "shell_files": 0,
        "dry_run_commands": 0,
        "baseline_snapshots": 0,
    }
    for path in ROOT.rglob("*.json"):
        if "state" not in path.parts:
            json.loads(path.read_text())
            counts["json_files"] += 1
    for path in ROOT.rglob("*.py"):
        if any(
            part in ("reference", "state", "__pycache__")
            for part in path.relative_to(ROOT).parts
        ):
            continue
        ast.parse(path.read_text(), filename=str(path))
        counts["python_files"] += 1
    commands = {launch.worker_role(n): launch.worker_command(n) for n in launch.NODES}
    commands.update({r: launch.control_command(r) for r in launch.control_roles()})
    commands[launch.MASTER_ROLE] = launch.render("master")
    for node, cfg in launch.NODES.items():
        for index, owner in cfg["owners"].items():
            commands[f"mooncake-owner-{node}-{index}"] = launch.owner_command(
                node, index, owner
            )[0]
    for path in ROOT.rglob("*.sh"):
        if any(part in ("reference", "state") for part in path.relative_to(ROOT).parts):
            continue
        subprocess.run(["bash", "-n", str(path)], check=True)
        counts["shell_files"] += 1
        if path.stem in commands:
            actual = subprocess.check_output(
                ["bash", str(path), "--dry-run"], text=True
            )
            require(
                shlex.split(actual) == commands[path.stem],
                f"Generated script drift: {path}",
            )
            counts["dry_run_commands"] += 1
    require(
        counts["dry_run_commands"] == len(commands), "Missing generated launch script"
    )
    for entry in json.loads((ROOT / "reference/source-files.json").read_text()):
        require(
            hashlib.sha256((ROOT / entry["snapshot"]).read_bytes()).hexdigest()
            == entry["sha256"],
            f"Baseline snapshot changed: {entry['snapshot']}",
        )
        counts["baseline_snapshots"] += 1
    launch.verify_control_assets()
    baseline = json.loads(
        (ROOT / "reference/production/launch-templates.json.txt").read_text()
    )
    old_plan = json.loads((ROOT / "reference/production/topology.json.txt").read_text())
    lock = json.loads((ROOT / "image-lock.json").read_text())
    require(launch.PLAN["engine_image"] == lock, "Engine image lock drift")
    base = lock
    image_evidence = ROOT / base["evidence_directory"]
    tag = base["image_ref"].split(":", 1)[1].split("@", 1)[0]
    for kind, digest in (
        ("manifest", base["manifest_digest"]),
        ("config", base["image_id"]),
    ):
        payload = (image_evidence / f"{tag}.{kind}.json").read_bytes()
        require(
            "sha256:" + hashlib.sha256(payload).hexdigest() == digest,
            f"Registry {kind} receipt does not match image lock",
        )
    image_config = json.loads((image_evidence / f"{tag}.config.json").read_text())
    require(
        image_config["architecture"] == "amd64" and image_config["os"] == "linux",
        "Wrong image architecture",
    )
    require(
        image_config["config"]["Labels"]["org.opencontainers.image.revision"]
        == base["source_revision"],
        "Base image source revision mismatch",
    )
    require(
        launch.PLAN["control_plane"]["image_id"] == base["image_id"],
        "Control plane must use the unchanged DS base image",
    )
    require(
        lock["build_status"] == "official_image_with_verified_python_overlay",
        "Missing handoff overlay",
    )
    overlay = lock["runtime_overlay"]
    manifest = json.loads((ROOT / overlay["manifest"]).read_text())
    require(
        manifest["base_revision"] == lock["source_revision"],
        "Overlay base revision drift",
    )
    require(
        manifest["patched_sha256"] == overlay["patched_sha256"]
        and manifest["base_sha256"] == overlay["base_sha256"],
        "Overlay lock drift",
    )
    require(
        hashlib.sha256(
            (ROOT / "patches/mooncake-handoff/mooncake_connector.py").read_bytes()
        ).hexdigest()
        == overlay["patched_sha256"],
        "Overlay payload checksum mismatch",
    )
    changed = {"--host", "--port", "--kv-transfer-config"}
    removed = {
        "--api-server-count",
        "--renderer-num-workers",
        "--middleware",
        "--enable-auto-tool-choice",
        "--mamba-cache-mode",
    }
    migrated = {"--speculative-config", "--additional-config", "--limit-mm-per-prompt"}
    invariant_flags = {}
    for role in ("prefill", "decode"):
        old_args = baseline[role]["docker"]
        before = flags(old_args[old_args.index("serve") + 2 :])
        new_args = launch.TEMPLATES[role]["docker"]
        after = flags([v for v in new_args[new_args.index("serve") + 2 :] if v != "--"])
        require(
            after["--data-parallel-address"] == "127.0.0.1",
            "DP1 native/Python handshake must use the same loopback address",
        )
        # Tool and reasoning parsing move to Dynamo; engine parsers are none.
        allowed = (
            changed | removed | migrated | {"--tool-call-parser", "--reasoning-parser"}
        )
        for key, value in before.items():
            if key not in allowed:
                require(after.get(key) == value, f"Unexpected {role} change: {key}")
        invariant_flags[role] = sorted(before.keys() - allowed)
        require(not (removed & after.keys()), "Python API-only argument remains")
        require(before["--mamba-cache-mode"] == "align", "Unexpected legacy Mamba mode")
        require(
            after["--tool-call-parser"] == after["--reasoning-parser"] == "none",
            "Native parsing must be delegated to Dynamo",
        )
        require(after["--prefix-caching-hash-algo"] == "sha256", "P/D hash mismatch")
        require(
            json.loads(before["--limit-mm-per-prompt"]) == {"video": 1}
            and "--limit-mm-per-prompt" not in after,
            "Unreviewed multimedia flag change",
        )
        expected_spec = json.loads(before["--speculative-config"])
        expected_spec["enable_adaptive_verification"] = False
        require(
            json.loads(after["--speculative-config"]) == expected_spec,
            "DSpark parameters changed beyond explicit non-adaptive verification",
        )
        expected_extra = json.loads(before["--additional-config"])
        expected_extra.pop("skip_kimi_decode_vision", None)
        require(
            json.loads(after["--additional-config"]) == expected_extra,
            "Unexpected model additional-config change",
        )
        env = dict(
            new_args[i + 1].split("=", 1)
            for i, v in enumerate(new_args)
            if v == "--env"
        )
        require(
            env["VLLM_ENABLE_CUDA_COMPATIBILITY"] == "1", "CUDA compatibility disabled"
        )
        require(
            not (
                {
                    "VLLM_MOONCAKE_STORE_DROP_CONSUMED_TAILS",
                    "VLLM_USE_V2_MODEL_RUNNER",
                    "VLLM_RPC_TIMEOUT",
                }
                & env.keys()
            ),
            "Obsolete production environment remains",
        )
        require(
            new_args[new_args.index("--platform") + 1] == lock["platform"],
            "Wrong platform",
        )
        require(
            launch.TEMPLATES[role]["image_ref"] == lock["image_ref"]
            and launch.TEMPLATES[role]["image_id"] == lock["image_id"]
            and launch.TEMPLATES[role]["source_commit"] == lock["source_revision"],
            "Engine template uses an unlocked image",
        )
        before_kv = json.loads(before["--kv-transfer-config"])
        after_kv = json.loads(after["--kv-transfer-config"])
        mooncake = after_kv
        if role == "prefill":
            before_store = before_kv["kv_connector_extra_config"]["connectors"][1]
            after_store = after_kv["kv_connector_extra_config"]["connectors"][1]
            extra = before_store["kv_connector_extra_config"]
            for key in (
                "mamba_checkpoint_retention",
                "cpu_bytes_to_use_per_rank",
                "enable_offload",
            ):
                extra.pop(key)
            extra["lookup_timeout_s"] = 30.0
            require(
                before_store == after_store, "Unreviewed MooncakeStore config change"
            )
            require(
                before_kv["kv_load_failure_policy"]
                == after_kv["kv_load_failure_policy"],
                "Prefill load-failure policy changed",
            )
            mooncake = after_kv["kv_connector_extra_config"]["connectors"][0]
            events = json.loads(after["--kv-events-config"])
            require(
                events["endpoint"] == "tcp://*:${event_port}"
                and events["replay_endpoint"] == "tcp://*:${replay_port}",
                "KV event publisher must bind its ports",
            )
            require(
                env["VLLM_MOONCAKE_STORE_SELECTIVE_LEASE"] == "1",
                "Missing Store lookup leases",
            )
        expected_extra = {
            "mooncake_protocol": "rdma",
            "device_name": "${devices}",
            "kv_lease_duration": 120,
        }
        if role == "prefill":
            expected_extra["request_handoff_bootstrap_address"] = (
                "${ip}:${bootstrap_port}"
            )
        require(
            mooncake
            == {
                "kv_connector": "MooncakeConnector",
                "kv_role": "kv_producer" if role == "prefill" else "kv_consumer",
                "kv_load_failure_policy": "fail",
                "kv_connector_extra_config": expected_extra,
            },
            "Unexpected Mooncake PD connector configuration",
        )
        require(
            not any(k.startswith(("UCX_", "VLLM_NIXL_", "NIXL_")) for k in env),
            "NIXL environment remains",
        )
        for key, value in {
            "MC_GID_INDEX": "3",
            "MC_MAX_MR_SIZE": "4294967296",
            "MC_SLICE_SIZE": "1048576",
            "MC_ENABLE_DEST_DEVICE_AFFINITY": "1",
            "VLLM_MOONCAKE_BOOTSTRAP_PORT": "${bootstrap_port}",
            "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT": "600",
            "VLLM_MOONCAKE_CONNECTOR_TIMEOUT": "30",
        }.items():
            require(env.get(key) == value, f"Mooncake setting differs: {role} {key}")
        require(
            "ai.infra.mooncake-handoff-sha256=" + overlay["patched_sha256"] in new_args,
            "Missing runtime overlay identity label",
        )
    require(launch.STORE["lookup_timeout_s"] == 30.0, "Store lookup timeout drift")
    require(
        not any(
            k.startswith("mamba_checkpoint") or k == "mamba_session_ttl_seconds"
            for k in launch.STORE
        ),
        "Custom KDA retention remains",
    )
    require(
        {n: c["role"] for n, c in launch.NODES.items()}
        == {"92": "prefill", "93": "decode"},
        "Expected P92 + D93, 1P1D",
    )
    require(
        lock["source_revision"][:12] in launch.STORE["cache_prefix"],
        "Store prefix is not isolated by image revision",
    )
    runtime_env = (ROOT / "engine-runtime-env.sh").read_text()
    require(
        runtime_env.index("export LD_LIBRARY_PATH=") < runtime_env.index("python3 -c"),
        "CUDA compatibility must be initialized before Python",
    )
    require(
        "ptxas-blackwell" in runtime_env and "[[ -x" in runtime_env,
        "Missing executable Blackwell ptxas check",
    )
    require(
        "source /launch/engine-runtime-env.sh"
        in (ROOT / "engine-entrypoint.sh").read_text(),
        "Engine bypasses runtime initialization",
    )
    entrypoint = (ROOT / "engine-entrypoint.sh").read_text()
    require(
        entrypoint.index("/launch/patches/mooncake-handoff/install.py")
        < entrypoint.index("exec vllm-rs"),
        "Engine starts before installing the handoff overlay",
    )
    owners = l2 = l3 = 0
    node_ports = {}
    for node, cfg in launch.NODES.items():
        old = old_plan["nodes"][node]
        require(
            cfg["model_image_id"] == lock["image_id"],
            f"Unpinned engine image on {node}",
        )
        require(
            lock["source_revision"][:12] in cfg["runtime_dir"],
            "Old compilation cache reused",
        )
        require(
            cfg["owner_image"] == old["owner_image"], f"Owner image changed on {node}"
        )
        require(
            set(map(str, cfg["owners"])) == set(old["owners"]), "Owner topology changed"
        )
        command = launch.worker_command(node)
        require(
            command[command.index("--name") + 1] == cfg["model_container"],
            "Docker container name has been displaced by another option",
        )
        require(
            old_plan["store"]["cache_prefix"] not in " ".join(command),
            "Production cache prefix leaked",
        )
        ports = launch.worker_ports(cfg["role"]) + [
            launch.PLAN["ports"][cfg["role"]]["system"]
        ]
        for index, owner in cfg["owners"].items():
            previous = old["owners"][str(index)]
            for key, value in previous.items():
                if key == "l2_gib" and node == "92" and int(index) < 4:
                    value = 192
                if key not in ("name", "storage_root"):
                    require(owner[key] == value, f"Owner {node}/{index} changed {key}")
            require(
                owner["storage_root"] != previous["storage_root"],
                "Production Store path reused",
            )
            owners += 1
            l2 += owner["l2_gib"]
            l3 += owner["l3_gib"]
            ports += [63040 + index, 63140 + index, 63240 + index]
        if node == launch.ROUTER_NODE:
            ports += [39620, 29620, 53379, 53380, 52561, 21503, 20590]
        require(len(ports) == len(set(ports)), f"Port collision on node {node}")
        require(all(1024 < p < 65536 for p in ports), "Invalid port")
        node_ports[node] = sorted(ports)
    require(
        (owners, l2, l3) == (12, 2592, 49160), "Store totals differ from selected nodes"
    )
    names = [cmd[cmd.index("--name") + 1] for cmd in commands.values()]
    require(
        len(names) == len(set(names))
        and all(n.startswith(launch.PREFIX) for n in names),
        "Container identity collision",
    )
    require(
        all(
            "--pull=never" in cmd
            or ("--pull" in cmd and cmd[cmd.index("--pull") + 1] == "never")
            for cmd in commands.values()
        ),
        "Unpinned image pull policy",
    )
    env = dict(
        line.split("=", 1)
        for line in (ROOT / "dynamo.env").read_text().splitlines()
        if line and not line.startswith("#")
    )
    require(
        env["DYN_NAMESPACE"] == launch.PLAN["container_prefix"],
        "Dynamo namespace mismatch",
    )
    require(
        env["ETCD_ENDPOINTS"] == "http://192.168.17.92:53379", "etcd endpoint mismatch"
    )
    for node in (n for n, c in launch.NODES.items() if c["role"] == "prefill"):
        conf = json.loads((ROOT / f"store/mooncake-{node}.json").read_text())
        require(
            conf["master_server_address"] == launch.STORE["master"],
            "Store master mismatch",
        )
        require(
            conf["device_name"] == ",".join(launch.network(node)["rdma"].values()),
            "RDMA mapping mismatch",
        )
        require(
            conf["enable_offload"] is True
            and conf["mode"] == "standalone-store"
            and conf["global_segment_size"] == 0
            and conf["local_buffer_size"] == 4 * 2**30,
            "Store offload or requester buffer changed",
        )
    result = {
        "status": "passed",
        "scope": "local static validation only; no remote or GPU execution",
        "counts": counts,
        "planned_gpu_count": 16,
        "planned_engine_count": 2,
        "planned_store": {"owners": owners, "l2_gib": l2, "l3_gib": l3},
        "preserved_engine_flags": invariant_flags,
        "ports_by_node": node_ports,
        "image_ref": lock["image_ref"],
        "image_id": lock["image_id"],
        "image_source_revision": lock["source_revision"],
        "image_build_status": lock["build_status"],
        "store_lookup_timeout_s": launch.STORE["lookup_timeout_s"],
        "pd_transport": "MooncakeConnector / RDMA / native-sidecar request handoff",
        "overlay_sha256": overlay["patched_sha256"],
        "runtime_validation": "not_run",
    }
    if args.write_report:
        (ROOT / "validation/static.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
