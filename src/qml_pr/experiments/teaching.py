"""Didactic XOR and computational accounting."""
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..common import read_json, write_json
from ..training import set_seed
from .core import COLORS, figure
from .quantum import Hybrid, variant


def xor(root, out, cfg):
    set_seed(42)
    inputs = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = torch.tensor([0, 1, 1, 0])
    spec = variant("D")
    model_q = Hybrid(spec, 42, classes=2)
    models = {"ANN": (nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 2)), inputs),
              "QNN": (model_q, torch.cat((inputs * 1.4, inputs * 0.8), dim=1))}
    (out / "circuit.txt").write_text(str(spec.circuit.draw()), encoding="utf-8")
    rows, histories = [], []
    for name, (model, x) in models.items():
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=.06)
        with torch.no_grad():
            initial_logits = model(x)
            initial_loss = criterion(initial_logits, y).item()
            before = {key: p.detach().clone() for key, p in model.named_parameters()}
        start = perf_counter()
        for epoch in range(1, 151):
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            histories.append((name, epoch, loss.item()))
        seconds = perf_counter() - start
        with torch.no_grad():
            logits = model(x)
            change = {k: float((p - before[k]).abs().max()) for k, p in model.named_parameters()}
        if name == "QNN":
            assert change["quantum.weight"] > .001
        rows.append({"model": name, "initial_predictions": initial_logits.argmax(1).tolist(),
                     "final_predictions": logits.argmax(1).tolist(), "initial_loss": initial_loss,
                     "final_loss": criterion(logits, y).item(), "accuracy": float((logits.argmax(1) == y).float().mean()),
                     "parameters": sum(p.numel() for p in model.parameters()), "max_update": change,
                     "training_seconds": seconds})
    write_json(out / "metrics.json", rows)
    history = pd.DataFrame(histories, columns=["model", "epoch", "loss"])
    history.to_csv(out / "training_history.csv", index=False)
    ax, save = figure(out, "xor_learning", "Época", "Entropía cruzada")
    for name, subset in history.groupby("model"):
        ax.plot(subset.epoch, subset.loss, color=COLORS[name], label=name)
    ax.legend()
    save()
    ax, save = figure(out, "ann_architecture", "", "")
    positions = [[(i, j-(n-1)/2) for j in range(n)] for i, n in enumerate([2, 4, 2])]
    for left, right in zip(positions, positions[1:]):
        for x0, y0 in left:
            for x1, y1 in right:
                ax.plot([x0, x1], [y0, y1], color="#b9c6d2", zorder=0)
    for layer, label in zip(positions, ["Entradas", "Tanh", "Logits"]):
        ax.scatter(*zip(*layer), color=COLORS["ANN"], s=140)
        ax.text(layer[0][0], -1.85, label, ha="center")
    ax.set_axis_off()
    save()
    return pd.DataFrame(rows)


def costs(root, out, cfg):
    profile = cfg["profile"]
    result = root / "results"
    source = next(p for p in sorted(result.glob(f"comparison_{profile}_*"), reverse=True)
                  if (p / "status.json").exists() and read_json(p / "status.json")["status"] == "COMPLETADO")
    data = pd.read_csv(source / "metrics.csv").dropna(subset=["parameters"])
    end = data.query("weighted").loc[lambda d: d.epoch.eq(d.epoch.max())]
    median = end.select_dtypes("number").drop(columns=["seed", "epoch"]).join(end.model).groupby("model").median()
    median.to_csv(out / "resources.csv")
    for column in ("training_seconds", "checkpoint_bytes", "rss_mib"):
        ax, save = figure(out, column, "Modelo", column)
        ax.bar(median.index, median[column], color=[COLORS["QNN"] if m.startswith("QNN") else COLORS["ANN"]
                                                   for m in median.index])
        save()
    rates = read_json(root / "configs/tariffs.json")
    estimates = []
    for model, row in median.iterrows():
        duration = row.training_seconds + row.preprocess_seconds + row.inference_seconds
        for name, rate in rates["hourly"].items():
            estimates.append((model, name, None if rate is None else duration / 3600 * rate))
        power, energy_rate = rates["local_watts"], rates["local_kwh"]
        estimates.append((model, "local_energy", None if None in (power, energy_rate)
                          else duration / 3600 * power / 1000 * energy_rate))
    table = pd.DataFrame(estimates, columns=["model", "scenario", "estimated_cost"])
    table.to_csv(out / "estimates.csv", index=False)
    shots_runs = sorted(result.glob(f"shots_{profile}_*"), reverse=True)
    shot_run = next((p for p in shots_runs if (p / "stability.json").exists()), None)
    qpu_table = []
    if shot_run is not None:
        tariff = rates["qpu_example"]
        for row in pd.read_csv(shot_run / "metrics.csv").drop_duplicates("shots").itertuples():
            amount = row.circuits * tariff["task_usd"] + row.total_shots * tariff["shot_usd"]
            qpu_table.append({"shots_per_circuit": row.shots, "hypothetical_tasks": row.circuits,
                              "total_shots": row.total_shots, "theoretical_usd": amount})
        pd.DataFrame(qpu_table).to_csv(out / "qpu_inference_scenario.csv", index=False)
        ax, save = figure(out, "qpu_inference_scenario", "Shots por circuito", "USD hipotéticos")
        ax.plot([r["shots_per_circuit"] for r in qpu_table], [r["theoretical_usd"] for r in qpu_table], marker="o")
        ax.set_xscale("log", base=2)
        save()
    write_json(out / "accounting.json", {"source": source.name, "gradient": "PyTorch reverse-mode through exact state",
                                         "jobs_qpu": 0, "shots_training": 0, "parameter_shift": False,
                                         "qpu_cost_measured": None, "qpu_scenario_from": shot_run.name if shot_run else None,
                                         "currency": rates["currency"], "tariffs": rates})
    return median[["training_seconds", "forward_seconds", "backward_seconds", "parameters", "checkpoint_bytes"]]
