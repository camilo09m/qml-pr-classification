"""Shared reproducibility and plotting for the extension."""
import os
from pathlib import Path

import matplotlib.pyplot as plt

from ..common import environment_metadata, new_run, read_json, sha256, write_json

COLORS = {"ANN": "#2364a0", "QNN": "#007c77", "reference": "#707782", "noise": "#d77128"}


def run_experiment(root, name, experiment, profile=None, **kwargs):
    root = Path(root)
    profile = profile or os.environ.get("QML_PROFILE", "smoke")
    config = read_json(root / "configs/extension.json")[profile]
    run_id, out = new_run(root, f"{name}_{profile}")
    config = {**config, "profile": profile, "run_id": run_id}
    write_json(out / "config.json", config)
    meta = environment_metadata(root)
    sources = [*(root / "src/qml_pr").rglob("*.py"), *(root / "configs").glob("*.json")]
    meta["source_sha256"] = {str(path.relative_to(root)): sha256(path) for path in sorted(sources)}
    write_json(out / "environment.json", meta)
    try:
        result = experiment(root, out, config, **kwargs)
        write_json(out / "status.json", {"status": "COMPLETADO"})
    except Exception as error:
        write_json(out / "status.json", {"status": "PARCIAL", "error": repr(error)})
        raise
    print(out.relative_to(root))
    return result


def figure(out, name, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.23)
    def save():
        for extension in ("png", "pdf"):
            fig.savefig(out / f"{name}.{extension}", dpi=250)
        plt.close(fig)
    return ax, save
