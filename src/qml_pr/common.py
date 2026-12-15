"""Rutas, procedencia y metadatos compartidos por ambos notebooks."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import psutil


def project_root(start=None):
    start = Path(start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        for root in [candidate, candidate / "qml-pr-classification"]:
            if (root / "configs/experimento.json").is_file():
                return root
    raise FileNotFoundError("Abre Jupyter desde qml-pr-classification o notebooks/.")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def new_run(root, prefix):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{prefix}_{stamp}_{uuid4().hex[:8]}"
    destination = Path(root) / "results" / run_id
    destination.mkdir(parents=True)
    return run_id, destination


def machine_info():
    memory = psutil.virtual_memory()
    info = {
        "platform": platform.platform(), "python": sys.version,
        "cpu": platform.processor(), "logical_cpus": psutil.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "ram_total_bytes": memory.total, "ram_available_bytes": memory.available,
    }
    # Contenedores: no usar la RAM del host si existe un límite de cgroup.
    cgroup_roots = [Path("/sys/fs/cgroup")]
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                relative = line.split("::", 1)[1].lstrip("/")
                cgroup_roots.insert(0, Path("/sys/fs/cgroup") / relative)
    except OSError:
        pass
    limits, available = [], [memory.available]
    for root in cgroup_roots:
        try:
            limit = int((root / "memory.max").read_text().strip())
            used = int((root / "memory.current").read_text().strip())
            limits.append(limit)
            available.append(max(0, limit - used))
        except (OSError, ValueError):
            continue
    info["cgroup_memory_limit_bytes"] = min(limits) if limits else None
    info["effective_available_bytes"] = min(available)
    return info


def environment_metadata(root):
    packages = ["qiskit", "qiskit-aer", "qiskit-machine-learning", "torch", "numpy",
                "scipy", "scikit-learn", "pandas", "matplotlib", "psutil"]
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=5)
        commit_id = commit.stdout.strip() if commit.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        commit_id = None
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "versions": versions, "git_commit": commit_id, "machine": machine_info()}
