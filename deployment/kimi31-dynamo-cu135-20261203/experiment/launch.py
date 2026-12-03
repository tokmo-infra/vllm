#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build and preflight the isolated K3.1 Dynamo + vLLM experiment."""

import argparse
import base64
import contextlib
import hashlib
import ipaddress
import json
import os
import re
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / "topology.json").read_text())
TEMPLATES = json.loads((ROOT / "launch-templates.json").read_text())
NODES = PLAN["nodes"]
for node_config in NODES.values():
    node_config["owners"] = {
        int(index): owner for index, owner in node_config["owners"].items()
    }
ACTIVE_PATH = ROOT / "active-deployment.json"
ACTIVE = (
    json.loads(ACTIVE_PATH.read_text())
    if ACTIVE_PATH.exists()
    else {"worker_nodes": list(NODES), "store_nodes": list(NODES)}
)


def active_nodes(key):
    selected = ACTIVE[key]
    if (
        not selected
        or len(selected) != len(set(selected))
        or set(selected) - NODES.keys()
    ):
        raise ValueError(f"Invalid {key} in active-deployment.json: {selected}")
    return {node: config for node, config in NODES.items() if node in selected}


ACTIVE_NODES = active_nodes("worker_nodes")
ACTIVE_STORE_NODES = active_nodes("store_nodes")
if {config["role"] for config in ACTIVE_NODES.values()} != {"prefill", "decode"}:
    raise ValueError("Active deployment needs both prefill and decode workers")
RELEASE = PLAN["release"]
DEPLOYMENT = Path(PLAN["container_deployment_dir"])
RESTART_POLICY = PLAN["restart_policy"]
PREFIX = PLAN["container_prefix"] + "-"
PORTS = {
    role: (ports["http"], ports["bootstrap"])
    for role, ports in PLAN["ports"].items()
    if role in ("prefill", "decode")
}
ROUTER_NODE = PLAN["router_node"]
MASTER_ROLE = f"mooncake-master-{ROUTER_NODE}"
STORE = PLAN["store"]
MODELS = PLAN["models"]
GIB = 2**30
OWNER_OVERHEAD_GIB = 32
OWNER_READY_TIMEOUT_SECONDS = 900
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def output(*command):
    return subprocess.check_output(command, text=True).strip()


def http(url):
    with HTTP.open(url, timeout=5) as response:
        require(response.status == 200, f"{url} returned HTTP {response.status}")
        return response.read()


def node_ip(node, rail=5):
    return f"11.{rail}.0.{node}"


def network(node):
    return PLAN["network_defaults"] | {
        key: NODES[node][key] for key in ("rdma", "interface") if key in NODES[node]
    }


def worker_role(node):
    return f"{NODES[node]['role']}-{node}"


def model_root(node):
    return Path(NODES[node].get("model_root", "/data/models"))


def runtime_dir(node):
    return Path(NODES[node]["runtime_dir"])


def worker_image_ref(node):
    config = NODES[node]
    return config.get("model_image_id", TEMPLATES[config["role"]]["image_id"])


def render(kind, **values):
    return [
        Template(arg).substitute(
            release=RELEASE,
            deployment=DEPLOYMENT,
            restart_policy=RESTART_POLICY,
            **values,
        )
        for arg in TEMPLATES[kind]["docker"]
    ]


def worker_command(node):
    config = NODES[node]
    role = worker_role(node)
    net = network(node)
    devices = list(net["rdma"].values())
    port, bootstrap_port = PORTS[config["role"]]
    models = model_root(node)
    return render(
        config["role"],
        container=config["model_container"],
        role=role,
        node=node,
        ip=node_ip(node),
        image_id=worker_image_ref(node),
        target_path=models / MODELS["target"],
        draft_path=models / MODELS["draft"],
        runtime=runtime_dir(node),
        interface=net["interface"],
        port=port,
        bootstrap_port=bootstrap_port,
        grpc_port=PLAN["ports"][config["role"]]["grpc"],
        dp_rpc_port=PLAN["ports"][config["role"]]["dp_rpc"],
        event_port=PLAN["ports"][config["role"]].get("events", 0),
        replay_port=PLAN["ports"][config["role"]].get("replay", 0),
        devices=",".join(devices),
        hcas=",".join(f"{device}:1" for device in devices),
        cache_prefix=STORE["cache_prefix"],
    )


def router_command():
    return control_command("router")


def owner_name(node, index):
    return NODES[node]["owners"][index].get("name", f"{PREFIX}owner-{node}-{index}")


def owner_path(owner):
    return Path(owner["storage_root"])


def owner_segment(node, index, owner):
    return f"{node_ip(node, owner['rails'][0])}:{63040 + index}"


def owner_command(node, index, owner):
    quota = str(owner["l3_gib"] * GIB)
    memory = str((owner["l2_gib"] + OWNER_OVERHEAD_GIB) * GIB)
    rdma = network(node)["rdma"]
    devices = ",".join(rdma[str(rail)] for rail in owner["rails"])
    libraries = "/usr/lib/x86_64-linux-gnu"
    command = [
        "docker",
        "run",
        "-d",
        "--name",
        owner_name(node, index),
        "--pull=never",
        "--runtime",
        "runc",
        "--network",
        "host",
        "--ipc",
        "private",
        "--cgroupns",
        "private",
        "--restart",
        "no",
        "--memory",
        memory,
        "--memory-swap",
        memory,
        "--cpuset-cpus",
        owner["cpus"],
        "--cpuset-mems",
        str(owner["numa"]),
        "--shm-size",
        "67108864",
        "--cap-add",
        "CAP_IPC_LOCK",
        "--cap-add",
        "CAP_SYS_NICE",
        "--security-opt",
        "seccomp=unconfined",
        "--device",
        "/dev/infiniband:/dev/infiniband:rwm",
        "--ulimit",
        "memlock=-1:-1",
        "--ulimit",
        "nofile=1048576:1048576",
        "--log-driver",
        "local",
        "--log-opt",
        "max-file=3",
        "--log-opt",
        "max-size=20m",
        "--mount",
        f"type=bind,src={owner_path(owner)},dst=/ssd",
    ]
    for name in ("libcuda.so.1", "libnvidia-ml.so.1"):
        path = f"{libraries}/{name}"
        command.extend(("--mount", f"type=bind,src={path},dst={path},readonly"))
    env = {
        "NVIDIA_VISIBLE_DEVICES": "void",
        "NO_PROXY": "*",
        "no_proxy": "*",
        "MC_GID_INDEX": "3",
        "MC_MAX_MR_SIZE": "4294967296",
        "MC_ENABLE_DEST_DEVICE_AFFINITY": "1",
        "MC_TE_FILTERS": devices,
        "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR": "bucket_storage_backend",
        "MOONCAKE_OFFLOAD_FILE_STORAGE_PATH": "/ssd",
        "MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES": quota,
        "MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE": quota,
        "MOONCAKE_OFFLOAD_BUCKET_MAX_PHYSICAL_BYTES": quota,
        "MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES": str(8 * GIB),
        "MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY": "lru",
        "MOONCAKE_OFFLOAD_ENABLE_DISK_WATERMARK_EVICTION": "true",
        "MOONCAKE_OFFLOAD_DISK_EVICTION_HIGH_WATERMARK_RATIO": "0.95",
        "MOONCAKE_OFFLOAD_DISK_EVICTION_LOW_WATERMARK_RATIO": "0.90",
        "MOONCAKE_OFFLOAD_BUCKET_DISK_SCAN_CACHE_MS": "500",
        "MOONCAKE_OFFLOAD_USE_URING": "true",
        "MOONCAKE_OFFLOAD_FLUSH_PARTIAL_BUCKETS": "true",
    }
    for key, value in env.items():
        command.extend(("--env", f"{key}={value}"))
    args = [
        "--entrypoint",
        "mooncake_client",
        NODES[node]["owner_image"],
        f"--host={owner_segment(node, index, owner)}",
        f"--port={63140 + index}",
        f"--master_server_address={STORE['master']}",
        "--metadata_server=P2PHANDSHAKE",
        "--protocol=rdma",
        f"--device_names={devices}",
        f"--global_segment_size={owner['l2_gib'] * GIB}",
        "--local_buffer_size=0",
        "--enable_offload=true",
        "--start_offload_rpc_server=true",
        "--enable_http_server=true",
        f"--http_port={63240 + index}",
    ]
    # Preserve the existing owner identity when applying the new Docker restart policy.
    config_digest = hashlib.sha256(json.dumps(command + args).encode()).hexdigest()
    command[command.index("--restart") + 1] = RESTART_POLICY
    command.extend(
        (
            "--label",
            f"ai.infra.deployment={RELEASE}",
            "--label",
            f"ai.infra.config-sha256={config_digest}",
        )
    )
    return command + args, config_digest


def expected_store():
    segments = {}
    l3_gib = 0
    for node, config in ACTIVE_STORE_NODES.items():
        for index, owner in config["owners"].items():
            segments[owner_segment(node, index, owner)] = owner["l2_gib"] * GIB
            l3_gib += owner["l3_gib"]
    return segments, l3_gib * GIB


def verify_store():
    metrics = http(STORE["metrics"]).decode()
    actual = {
        segment: int(float(value))
        for segment, value in re.findall(
            r'^segment_total_capacity_bytes\{segment="([^"]+)"\} (\S+)$', metrics, re.M
        )
    }
    expected, l3 = expected_store()
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    wrong_size = sorted(
        key for key in expected.keys() & actual.keys() if actual[key] != expected[key]
    )
    require(
        actual == expected,
        f"Mooncake owner mismatch, missing={missing}, extra={extra}, "
        f"wrong size={wrong_size}",
    )
    totals = [
        ("master_total_capacity_bytes", sum(expected.values())),
        ("master_total_file_capacity_bytes", l3),
    ]
    for name, size in totals:
        value = re.search(rf"^{name} (\S+)$", metrics, re.M)
        require(value and int(float(value[1])) == size, f"{name} must be {size}")
    print(
        f"Mooncake ready | {len(expected)} owners "
        f"| L2 {sum(expected.values()) // GIB} GiB"
        f" | L3 quota {l3 // GIB} GiB",
        flush=True,
    )


def require_node(node, interface=None):
    addresses = json.loads(output("ip", "-j", "-4", "address", "show"))
    require(
        any(
            address["local"] == node_ip(node)
            for link in addresses
            if interface is None or link["ifname"] == interface
            for address in link.get("addr_info", [])
        ),
        f"Run this command on node {node} ({node_ip(node)})",
    )


def require_image(image_ref, revision=None):
    (obj,) = json.loads(output("docker", "image", "inspect", image_ref))
    if image_ref.startswith("sha256:"):
        require(obj["Id"] == image_ref, f"Missing pinned image {image_ref}")
    labels = obj["Config"].get("Labels") or {}
    if revision:
        require(
            labels.get("org.opencontainers.image.revision") == revision,
            f"Image {image_ref} must be from {revision}",
        )
    return obj["Id"]


def require_free_ports(*ports):
    for port in ports:
        require(
            not output("ss", "-H", "-ltn", f"sport = :{port}"),
            f"Port {port} is occupied",
        )


def container_id(name):
    return output(
        "docker", "container", "ls", "--all", "--quiet", "--filter", f"name=^/{name}$"
    )


def validate_existing(command):
    name = command[command.index("--name") + 1]
    if not container_id(name):
        return False
    (obj,) = json.loads(output("docker", "container", "inspect", name))
    refs = {worker_image_ref(node) for node in NODES}
    (image,) = [arg for arg in command if arg in refs]
    index = command.index(image)
    image_id = require_image(image, PLAN["engine_image"]["source_revision"])
    config = obj["Config"]
    require(
        obj["Image"] == image_id and config["Cmd"] == command[index + 1 :],
        f"{name} image or arguments differ from this release",
    )
    env = set(config["Env"])
    for i, flag in enumerate(command[:index]):
        if flag == "--env":
            require(
                command[i + 1] in env,
                f"{name} environment differs at {command[i + 1].split('=')[0]}",
            )
        elif flag == "--entrypoint":
            require(
                config["Entrypoint"] == [command[i + 1]], f"{name} entrypoint differs"
            )
        elif flag == "--label":
            key, value = command[i + 1].split("=", 1)
            require(
                (config.get("Labels") or {}).get(key) == value,
                f"{name} label differs: {key}",
            )
        elif flag == "--mount":
            spec = command[i + 1].split(",")
            mount = dict(field.split("=", 1) for field in spec if "=" in field)
            require(
                any(
                    m["Source"] == mount["src"]
                    and m["Destination"] == mount["dst"]
                    and m["RW"] == ("readonly" not in spec)
                    for m in obj["Mounts"]
                ),
                f"{name} mount differs at {mount['dst']}",
            )
    require(
        obj["HostConfig"]["RestartPolicy"]["Name"] == RESTART_POLICY,
        f"{name} restart policy differs",
    )
    state = obj["State"]["Status"]
    require(state in ("running", "exited", "created"), f"{name} state is {state}")
    return state == "running"


def require_idle_gpus():
    processes = output(
        "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"
    )
    require(not processes, "GPU compute processes are running")
    gpus = output(
        "nvidia-smi", "--query-gpu=name", "--format=csv,noheader"
    ).splitlines()
    require(
        len(gpus) == 8 and all("B300" in gpu for gpu in gpus),
        "Expected eight B300 GPUs",
    )


def require_rdma(node):
    for rail, device in network(node)["rdma"].items():
        port = Path(f"/sys/class/infiniband/{device}/ports/1")
        address = ipaddress.IPv6Address(
            (port / "gids/3").read_text().strip()
        ).ipv4_mapped
        require(
            str(address) == node_ip(node, rail)
            and (port / "gid_attrs/types/3").read_text().strip() == "RoCE v2"
            and (port / "state").read_text().strip() == "4: ACTIVE",
            f"{device}:1 must be active with RoCE v2 GID 3 for {node_ip(node, rail)}",
        )


def require_models(node):
    target = model_root(node) / MODELS["target"]
    draft = model_root(node) / MODELS["draft"]
    index = target / "model.safetensors.index.json"
    for path, key in (
        (target / "config.json", "target_config_sha256"),
        (draft / "config.json", "draft_config_sha256"),
        (index, "target_index_sha256"),
    ):
        require(path.is_file(), f"Missing model file {path}")
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == MODELS[key],
            f"Model file checksum mismatch: {path}",
        )
    shards = set(json.loads(index.read_text())["weight_map"].values())
    require(
        sum((target / shard).stat().st_size for shard in shards)
        == MODELS["target_weights_bytes"],
        f"Main model shards do not match the weight size under {target}",
    )
    require(
        (draft / "model.safetensors").stat().st_size == MODELS["draft_weights_bytes"],
        f"Draft weights do not match the pinned revision under {draft}",
    )


def require_master():
    host, port = STORE["master"].split(":")
    with socket.create_connection((host, int(port)), timeout=5):
        pass


def prepare_master():
    require_install_root()
    require_node(ROUTER_NODE)
    require_image(TEMPLATES["master"]["image_id"])
    command = render("master")
    name = command[command.index("--name") + 1]
    require(not container_id(name), f"Container {name} already exists")
    port_flags = ("--rpc_port=", "--metrics_port=", "--http_metadata_server_port=")
    require_free_ports(
        *(int(arg.split("=", 1)[1]) for arg in command if arg.startswith(port_flags))
    )


def prepare_store_config(node, execute):
    relative = Path("store") / f"mooncake-{node}.json"
    payload = (ROOT / relative).read_bytes()
    config = json.loads(payload)
    require(
        config["master_server_address"] == STORE["master"]
        and config["device_name"] == ",".join(network(node)["rdma"].values()),
        f"Mooncake client configuration mismatch on {node}",
    )
    target = DEPLOYMENT / relative
    if execute and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent) as staged:
            staged.write(payload)
            staged.flush()
            os.chmod(staged.name, 0o644)
            with contextlib.suppress(FileExistsError):
                os.link(staged.name, target)
    if execute or target.exists() or target.is_symlink():
        require(
            target.is_file() and target.read_bytes() == payload,
            f"Mooncake client configuration differs from the package: {target}",
        )


def prepare_worker(node, execute):
    require(node in ACTIVE_NODES, f"Node {node} is detached in active-deployment.json")
    config = NODES[node]
    require_node(node, network(node)["interface"])
    require_image(worker_image_ref(node), PLAN["engine_image"]["source_revision"])
    require_install_root()
    if validate_existing(worker_command(node)):
        return
    require_idle_gpus()
    require_free_ports(*worker_ports(config["role"]))
    require_rdma(node)
    require_models(node)

    runtime = runtime_dir(node)
    if config["role"] == "prefill":
        require_master()
        prepare_store_config(node, execute)
    if execute:
        DEPLOYMENT.mkdir(parents=True, exist_ok=True)
        for name in (
            "cache",
            "triton",
            "hf-cache",
            "vllm-cache",
            "flashinfer-cache",
            "cuda-cache",
        ):
            (runtime / name).mkdir(parents=True, exist_ok=True)


def worker_ports(role):
    p = PLAN["ports"][role]
    return [
        p["http"],
        p["grpc"],
        p["dp_rpc"],
        *([p["bootstrap"], p["events"], p["replay"]] if role == "prefill" else []),
    ]


def verify_mooncake_bootstrap(node):
    port = PLAN["ports"]["prefill"]["bootstrap"]
    entries = json.loads(http(f"http://{node_ip(node)}:{port}/query"))
    require(set(entries) == {"0"}, "Expected one DP1 Mooncake engine")
    entry = entries["0"]
    workers = entry["worker_addr"]
    require(
        bool(entry["engine_id"]) and set(workers) == {str(i) for i in range(8)},
        "Mooncake bootstrap must register all 8 TP workers",
    )
    require(
        all(set(peer) == {"0"} and peer["0"] for peer in workers.values()),
        "Expected PP1 address on every Mooncake TP worker",
    )


def verify_workers():
    for node, config in ACTIVE_NODES.items():
        p = PLAN["ports"][config["role"]]
        http(f"http://{node_ip(node)}:{p['http']}/health")
        with socket.create_connection((node_ip(node), p["grpc"]), timeout=5):
            pass
        if config["role"] == "prefill":
            verify_mooncake_bootstrap(node)


def validate_discovery_cards(cards):
    roles = [card["worker_type"] for card in cards]
    expected = sorted(config["role"] for config in ACTIVE_NODES.values())
    require(sorted(roles) == expected, f"Expected workers {expected}, found {roles}")
    # TP8 is one engine per node. DS uses DP; its worker count is not applicable.
    require(
        all(card["runtime_config"]["data_parallel_size"] == 1 for card in cards),
        "Expected DP1 on every K3.1 worker",
    )


def verify_discovery():
    prefix = ("v1/mdc/" + PLAN["container_prefix"] + "/").encode()
    query = {
        "key": base64.b64encode(prefix).decode(),
        "range_end": base64.b64encode(prefix[:-1] + bytes([prefix[-1] + 1])).decode(),
    }
    request = urllib.request.Request(
        f"http://192.168.17.{ROUTER_NODE}:{PLAN['ports']['etcd_client']}/v3/kv/range",
        data=json.dumps(query).encode(),
        headers={"Content-Type": "application/json"},
    )
    with HTTP.open(request, timeout=5) as response:
        discovery = json.load(response)
    cards = [
        json.loads(base64.b64decode(row["value"]))["card_json"]
        for row in discovery.get("kvs", [])
    ]
    validate_discovery_cards(cards)
    return cards


def prepare_router():
    prepare_control("router", False)


def owner_state(name, config_digest=None):
    if not container_id(name):
        return "missing"
    actual = output(
        "docker",
        "container",
        "inspect",
        "--format",
        '{{.State.Running}} {{index .Config.Labels "ai.infra.config-sha256"}}',
        name,
    )
    running, _, digest = actual.partition(" ")
    if config_digest is not None:
        require(
            digest == config_digest,
            f"Owner {name} exists with a different configuration",
        )
    return "running" if running == "true" else "stopped"


def wait_owner(node, index):
    url = f"http://127.0.0.1:{63240 + index}/health"
    name = owner_name(node, index)
    deadline = time.monotonic() + OWNER_READY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        require(
            output(
                "docker", "container", "inspect", "--format", "{{.State.Running}}", name
            )
            == "true",
            f"Owner {name} exited",
        )
        try:
            http(url)
        except (OSError, RuntimeError):
            time.sleep(2)
        else:
            return
    raise RuntimeError(f"Owner {name} did not become healthy on {url}")


def require_owner_disk(owner):
    disk = Path(owner["disk"])
    require(os.path.ismount(disk), f"Expected local SSD mount {disk}")
    if "disk_uuid" in owner:
        mounted_uuid = output("findmnt", "-n", "-o", "UUID", "--mountpoint", str(disk))
        require(
            mounted_uuid == owner["disk_uuid"],
            f"Unexpected filesystem on {disk}: {mounted_uuid}",
        )
    path = owner_path(owner)
    require(
        path.resolve().is_relative_to(disk.resolve())
        and path.resolve() != disk.resolve(),
        f"Owner path is outside {disk}: {path}",
    )
    if path.exists():
        require(
            path.is_dir() and path.stat().st_dev == disk.stat().st_dev,
            f"Owner path is not a directory on {disk}: {path}",
        )


def require_owner_capacity(node, owners, selected):
    config = NODES[node]
    candidate = owners[selected]
    size = (candidate["l2_gib"] + OWNER_OVERHEAD_GIB) * GIB
    available_kib = int(
        re.search(r"^MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text(), re.M)[1]
    )
    require(
        available_kib * 1024 >= size + 256 * GIB,
        f"Node {node} needs {size // GIB + 256} GiB available RAM",
    )
    numa = candidate["numa"]
    info = Path(f"/sys/devices/system/node/node{numa}/meminfo").read_text()
    fields = {
        key: int(value)
        for key, value in re.findall(
            r" (MemFree|Active\(file\)|Inactive\(file\)|Dirty|Writeback):\s+(\d+)", info
        )
    }
    clean_file = (
        fields["Active(file)"]
        + fields["Inactive(file)"]
        - fields["Dirty"]
        - fields["Writeback"]
    )
    reclaimable = fields["MemFree"] + max(0, clean_file)
    require(
        reclaimable * 1024 >= size + 64 * GIB,
        f"NUMA {numa} on {node} needs {size // GIB + 64} GiB free or clean file memory",
    )
    disk = candidate["disk"]
    budget = config["disk_reserve_gib"] * GIB
    for owner in owners.values():
        if owner["disk"] == disk:
            require_owner_disk(owner)
            path = owner_path(owner)
            used = (
                int(output("du", "-s", "-x", "-B1", str(path)).split()[0])
                if path.exists()
                else 0
            )
            budget += max(0, owner["l3_gib"] * GIB - used)
    stat = os.statvfs(disk)
    require(
        stat.f_bavail * stat.f_frsize >= budget,
        f"{disk} on {node} needs {budget / GIB:.1f} GiB free "
        "for the remaining quotas and reserve",
    )


def prepare_owner(node, index, execute):
    require_install_root()
    require(
        node in ACTIVE_STORE_NODES,
        f"Store node {node} is detached in active-deployment.json",
    )
    config = NODES[node]
    owners = config["owners"]
    owner = owners[index]
    require_node(node, network(node)["interface"])
    require_image(config["owner_image"])
    require_master()
    require_rdma(node)
    require_owner_disk(owner)
    state = owner_state(owner_name(node, index), owner_command(node, index, owner)[1])
    for rail in owner["rails"]:
        device = network(node)["rdma"][str(rail)]
        numa = (
            Path(f"/sys/class/infiniband/{device}/device/numa_node").read_text().strip()
        )
        require(
            int(numa) == owner["numa"],
            f"{device} is on the wrong NUMA node for owner {index}",
        )
    if state != "running":
        require_owner_capacity(node, owners, index)
        require_free_ports(63040 + index, 63140 + index, 63240 + index)
        if execute:
            owner_path(owner).mkdir(parents=True, exist_ok=True)
    elif not execute:
        http(f"http://127.0.0.1:{63240 + index}/health")
    return state


def require_install_root():
    require(
        ROOT.resolve() == DEPLOYMENT.resolve(),
        f"Install this whole directory at {DEPLOYMENT} before launching",
    )


def control_roles():
    return {"router": ROUTER_NODE, "etcd": ROUTER_NODE} | {
        f"sidecar-{worker_role(node)}": node for node in NODES
    }


def control_command(role):
    node = control_roles()[role]
    name = PREFIX + ("frontend" if role == "router" else role)
    image = PLAN["control_plane"]["image_id"]
    command = [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "--pull",
        "never",
        "--platform",
        "linux/amd64",
        "--network",
        "host",
        "--ipc",
        "private",
        "--runtime",
        "runc",
        "--restart",
        RESTART_POLICY,
        "--cpuset-cpus",
        NODES[node]["control_cpus"],
        "--cpuset-mems",
        "0",
        "--ulimit",
        "nofile=1048576:1048576",
        "--env",
        "NVIDIA_VISIBLE_DEVICES=void",
        "--log-driver",
        "local",
        "--log-opt",
        "max-file=5",
        "--log-opt",
        "max-size=128m",
        "--label",
        f"ai.infra.release={RELEASE}",
        "--label",
        f"ai.infra.role={role}",
        "--mount",
        f"type=bind,src={DEPLOYMENT},dst=/launch,readonly",
    ]
    if role == "etcd":
        host = f"192.168.17.{node}"
        client = f"http://{host}:{PLAN['ports']['etcd_client']}"
        peer = f"http://{host}:{PLAN['ports']['etcd_peer']}"
        return command + [
            "--mount",
            f"type=bind,src={DEPLOYMENT}/state/etcd,dst=/etcd-data",
            "--entrypoint",
            "/launch/bin/etcd",
            image,
            "--name",
            "k31-experiment",
            "--data-dir",
            "/etcd-data",
            "--listen-client-urls",
            client,
            "--advertise-client-urls",
            client,
            "--listen-peer-urls",
            peer,
            "--initial-advertise-peer-urls",
            peer,
            "--initial-cluster",
            f"k31-experiment={peer}",
            "--initial-cluster-token",
            PLAN["container_prefix"],
            "--initial-cluster-state",
            "new",
        ]
    if role == "router":
        system_port = PLAN["ports"]["frontend_system"]
        args = [
            "-m",
            "dynamo.frontend",
            "--http-port",
            str(PLAN["ports"]["frontend"]),
            "--router-mode",
            "kv",
            "--router-session-affinity-ttl-secs",
            "14400",
        ]
    else:
        kind = NODES[node]["role"]
        ports = PLAN["ports"][kind]
        system_port = ports["system"]
        args = [
            "-m",
            "dynamo.vllm.sidecar",
            "--grpc-endpoint",
            f"127.0.0.1:{ports['grpc']}",
            "--grpc-startup-deadline-secs",
            "9000",
            "--namespace",
            PLAN["container_prefix"],
            "--disaggregation-mode",
            kind,
            "--dyn-tool-call-parser",
            "kimi_k3",
            "--dyn-reasoning-parser",
            "kimi_k3",
        ]
        if kind == "prefill":
            args += ["--component", "prefill"]
    return command + [
        "--env-file",
        str(DEPLOYMENT / "dynamo.env"),
        "--env",
        f"DYN_SYSTEM_PORT={system_port}",
        "--mount",
        f"type=bind,src={model_root(node) / MODELS['target']},dst=/model,readonly",
        "--mount",
        (
            f"type=bind,src={DEPLOYMENT}/control-plane-model-config.json,"
            "dst=/model/config.json,readonly"
        ),
        "--workdir",
        "/launch",
        "--entrypoint",
        "/bin/bash",
        image,
        "/launch/dynamo-entrypoint.sh",
        *args,
    ]


def verify_control_assets():
    lock = json.loads((ROOT / PLAN["control_plane"]["wheel_lock"]).read_text())
    for entry in lock:
        path = ROOT / "wheels" / entry["filename"]
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"],
            f"Dynamo wheel checksum mismatch: {path}",
        )
    require(
        hashlib.sha256((ROOT / "bin/etcd").read_bytes()).hexdigest()
        == PLAN["control_plane"]["etcd_binary_sha256"],
        "etcd checksum mismatch",
    )


def prepare_control(role, execute):
    require_install_root()
    node = control_roles()[role]
    require_node(node)
    require_image(
        PLAN["control_plane"]["image_id"], PLAN["control_plane"]["source_revision"]
    )
    verify_control_assets()
    command = control_command(role)
    name = command[command.index("--name") + 1]
    require(
        not container_id(name),
        f"Container {name} already exists; inspect before replacement",
    )
    if role == "etcd":
        require_free_ports(PLAN["ports"]["etcd_client"], PLAN["ports"]["etcd_peer"])
        if execute:
            (DEPLOYMENT / "state/etcd").mkdir(parents=True, exist_ok=True)
        return
    http(f"http://192.168.17.{ROUTER_NODE}:{PLAN['ports']['etcd_client']}/health")
    require(
        (model_root(node) / MODELS["target"] / "config.json").is_file(),
        f"Model configuration missing on {node}",
    )
    original = json.loads(
        (model_root(node) / MODELS["target"] / "config.json").read_text()
    )
    control = json.loads((ROOT / "control-plane-model-config.json").read_text())
    require(
        original["model_type"] == "kimi_k31"
        and control == original | {"model_type": "kimi_k3"},
        "Control metadata must only alias the tokenizer's model type",
    )
    if role == "router":
        require_free_ports(PLAN["ports"]["frontend"], PLAN["ports"]["frontend_system"])
        verify_store()
        verify_workers()
        verify_discovery()
    else:
        ports = PLAN["ports"][NODES[node]["role"]]
        require_free_ports(ports["system"])
        http(f"http://127.0.0.1:{ports['http']}/health")
        with socket.create_connection(("127.0.0.1", ports["grpc"]), timeout=5):
            pass
        if NODES[node]["role"] == "prefill":
            verify_mooncake_bootstrap(node)


def main():
    workers = {worker_role(node): node for node in NODES}
    owners = {
        f"mooncake-owner-{node}-{index}": (node, index)
        for node, config in NODES.items()
        for index in config["owners"]
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "role",
        choices=(
            *workers,
            MASTER_ROLE,
            *owners,
            *control_roles(),
            "verify-store",
            "verify-workers",
            "verify-discovery",
        ),
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--check", action="store_true", help="check prerequisites without starting"
    )
    modes.add_argument(
        "--prepare", action="store_true", help="prepare paths for this role"
    )
    modes.add_argument(
        "--wait-ready",
        action="store_true",
        help="wait for this owner to become healthy",
    )
    args = parser.parse_args()
    if args.wait_ready and args.role not in owners:
        parser.error("--wait-ready requires an owner role")
    try:
        if args.role == "verify-store":
            require_node(ROUTER_NODE)
            verify_store()
            return
        if args.role == "verify-workers":
            verify_workers()
            return
        if args.role == "verify-discovery":
            verify_discovery()
            return
        if args.wait_ready:
            wait_owner(*owners[args.role])
        elif args.role in owners:
            state = prepare_owner(*owners[args.role], execute=args.prepare)
            if args.prepare:
                print(state)
        elif args.role in workers:
            prepare_worker(workers[args.role], args.prepare)
        elif args.role == MASTER_ROLE:
            prepare_master()
        else:
            prepare_control(args.role, args.prepare)
        if args.check and args.role != "verify-store":
            print(f"{args.role} prerequisites passed")
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{args.role}: {error}\n")


if __name__ == "__main__":
    main()
