"""Fixed final test, validation-selected variants and matched budgets."""
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

from ..common import read_json, sha256, write_json
from ..data import FAMILIES, demo_dataset, make_preprocessor
from ..models import ClassicalMLP, parameter_count
from ..training import metrics, set_seed
from .core import COLORS, figure
from .quantum import ExactQuantum, Hybrid, scaled, variant
from .representation import texts


def experiment_data(root, cfg, out, real=False):
    settings = read_json(root / "configs/experimento.json")
    if real:
        from .representation import pilot_frame
        frame = pilot_frame(root)
        topology = StratifiedGroupKFold(5, shuffle=True, random_state=42)
        splits = topology.split(frame, frame.label, frame.repository)
        dev, test = next((dev, test) for dev, test in splits
                         if frame.label.iloc[dev].nunique() == 5 and frame.label.iloc[test].nunique() == 5)
        d = frame.iloc[dev]
        folds = StratifiedGroupKFold(3, shuffle=True, random_state=42)
        fit, validation = next((fit, val) for fit, val in folds.split(d, d.label, d.repository)
                               if d.label.iloc[fit].nunique() == 5 and d.label.iloc[val].nunique() == 5)
    else:
        frame = demo_dataset(settings["expected_counts"], settings["seed"])
        if cfg["limit_per_class"]:
            frame = frame.groupby("label", sort=False).head(cfg["limit_per_class"]).reset_index(drop=True)
        dev, test = train_test_split(np.arange(len(frame)), test_size=.2, stratify=frame.label, random_state=42)
        fit, validation = next(StratifiedKFold(3, shuffle=True, random_state=42).split(dev, frame.label.iloc[dev]))
    split = {"fit": dev[fit], "validation": dev[validation], "test": test}
    dataset = out / ("pilot_snapshot.csv" if real else "synthetic_dataset.csv")
    frame.to_csv(dataset, index=False)
    pd.concat([frame.iloc[rows][["pr_id", "label"] + (["repository"] if real else [])].assign(split=name) for name, rows in split.items()]).to_csv(
        out / "split.csv", index=False)
    write_json(out / "dataset.json", {"kind": "real_documented_pilot" if real else "synthetic", "sha256": sha256(dataset),
                                     "features": ["title", "body"], "split_seed": 42})
    return settings, frame, split


def features(settings, frame, split, dimensions):
    pipeline = make_preprocessor({**settings, "n_components": dimensions})
    raw = texts(frame)
    targets = frame.label.map({label: i for i, label in enumerate(FAMILIES)}).to_numpy()
    start = perf_counter()
    pipeline.fit(raw[split["fit"]])
    groups = {name: (pipeline.transform(raw[indices]).astype(np.float32), targets[indices])
              for name, indices in split.items()}
    return groups, perf_counter() - start, pipeline


def predict(model, arrays):
    x, y = arrays
    start = perf_counter()
    with torch.no_grad():
        pred = model(torch.from_numpy(x)).argmax(1).numpy()
    return pred, perf_counter() - start


def fit_model(model, data, cfg, seed, weighted, checkpoint):
    set_seed(seed)
    x, y = map(torch.from_numpy, data["fit"])
    xv, yv = map(torch.from_numpy, data["validation"])
    weights = compute_class_weight("balanced", classes=np.arange(5), y=y.numpy()) if weighted else None
    criterion = nn.CrossEntropyLoss(weight=None if weights is None else torch.tensor(weights, dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=.03)
    rng = torch.Generator().manual_seed(seed)
    process = psutil.Process()
    started = perf_counter()
    history = []
    for epoch in range(1, max(cfg["epochs"]) + 1):
        if perf_counter() - started > cfg["max_seconds"]:
            raise TimeoutError("Se excedió el presupuesto de tiempo por modelo.")
        epoch_start = perf_counter()
        forward = backward = loss_sum = normalizer = 0.
        for batch in torch.randperm(len(x), generator=rng).split(64):
            if process.memory_info().rss / 2**20 > cfg["max_rss_mib"]:
                raise MemoryError("Se excedió el presupuesto RSS por modelo.")
            optimizer.zero_grad(set_to_none=True)
            start = perf_counter()
            loss = criterion(model(x[batch]), y[batch])
            forward += perf_counter() - start
            if not torch.isfinite(loss):
                raise RuntimeError("Loss no finita")
            start = perf_counter()
            loss.backward()
            backward += perf_counter() - start
            if any(not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError("Gradiente no finito")
            optimizer.step()
            batch_weight = len(batch) if weights is None else weights[y[batch].numpy()].sum()
            loss_sum += loss.item() * batch_weight
            normalizer += batch_weight
        with torch.no_grad():
            logits = model(xv)
            validation_loss = criterion(logits, yv).item()
            f1 = metrics(yv.numpy(), logits.argmax(1).numpy())["macro_f1"]
        history.append({"epoch": epoch, "loss": loss_sum / normalizer, "val_loss": validation_loss,
                        "val_macro_f1": f1, "seconds": perf_counter() - epoch_start,
                        "forward_seconds": forward, "backward_seconds": backward,
                        "rss_mib": process.memory_info().rss / 2**20,
                        "exact_statevectors": model.quantum.evaluations if isinstance(model, Hybrid) else 0})
        if epoch in cfg["epochs"]:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                        "batch_rng": rng.get_state(), "torch_rng": torch.get_rng_state()},
                       checkpoint(epoch))
    return pd.DataFrame(history)


def _graphs(out, rows, history):
    summary = rows.loc[rows.epoch.eq(rows.epoch.max()) & rows.weighted.eq(True)]
    if summary.empty:
        return
    for column, ylabel in (("macro_f1", "Macro-F1"), ("training_seconds", "Tiempo (s)"),
                          ("rss_mib", "RSS del proceso (MiB)")):
        ax, save = figure(out, column, "Modelo", ylabel)
        groups = summary.groupby("model")[column].agg(["mean", "std"]).dropna(subset=["mean"])
        palette = [COLORS["QNN"] if k.startswith("QNN") else COLORS["ANN"] if k.startswith("ANN")
                   else COLORS["reference"] for k in groups.index]
        ax.bar(groups.index, groups["mean"], yerr=groups["std"].fillna(0), color=palette)
        ax.tick_params(axis="x", labelrotation=30)
        save()
    ax, save = figure(out, "training_curves", "Época", "Loss media")
    for name, group in history[history.weighted].groupby("model"):
        by_epoch = group.groupby("epoch")[["loss", "val_loss"]].mean()
        line, = ax.plot(by_epoch.index, by_epoch.loss, label=name)
        ax.plot(by_epoch.index, by_epoch.val_loss, "--", color=line.get_color())
    ax.legend(fontsize=7)
    save()


def train_suite(root, out, cfg, mode="comparison", real=False):
    settings, frame, split = experiment_data(root, cfg, out, real=real)
    arrays = {}
    cache = out / "evaluation_arrays.npz"
    # Same sample order and preprocessing for every four-feature model.
    dimensions_available = (2, 4, 8) if cfg["limit_per_class"] else (2, 4, 8, 32)
    for dimensions in dimensions_available:
        data, prep, _ = features(settings, frame, split, dimensions)
        arrays[dimensions] = (data, prep)
    np.savez_compressed(cache, x=arrays[4][0]["test"][0], y=arrays[4][0]["test"][1],
                        ids=frame.pr_id.iloc[split["test"]].to_numpy(dtype=str))
    if mode == "scale":
        pairs = sorted({(q, 4) for q in cfg["qubits"]} |
                       {(q, d) for q, d in [(2, 2), (4, 8), (8, 8)] if q in cfg["qubits"]})
        candidates = {f"QNN-{q}q-{d}d": (d, scaled(q, d)) for q, d in pairs}
        cfg = {**cfg, "seeds": cfg["seeds"][:1], "epochs": [min(6, max(cfg["epochs"]))]}
    else:
        candidates = {f"QNN-{key}": (4, variant(key)) for key in "ABCD"}
    if mode == "ablation":
        cfg = {**cfg, "seeds": cfg["seeds"][:3], "epochs": [min(30, max(cfg["epochs"]))]}
    if mode == "comparison":
        candidates.update({"ANN-2": (4, None), "ANN-8": (4, None)})
        if 32 in arrays:
            candidates["ANN-32d"] = (32, None)
    write_json(out / "effective_config.json", cfg)
    if real and cfg["profile"] == "smoke":
        candidates = {name: candidates[name] for name in ("ANN-2", "QNN-B")}
    for name, (_, spec) in candidates.items():
        if spec:
            (out / f"{name}.txt").write_text(str(spec.circuit.draw(output="text")), encoding="utf-8")
    write_json(out / "circuits.json", {name: spec.resources() for name, (_, spec) in candidates.items() if spec})
    histories, jobs, summaries, predictions, reports = [], [], [], [], []
    for name, (dimensions, spec) in candidates.items():
        for weighted in ([False, True] if mode == "comparison" else [True]):
            for seed in cfg["seeds"]:
                set_seed(seed)
                if spec:
                    model = Hybrid(spec, seed)
                elif name == "ANN-2":
                    model = ClassicalMLP()
                else:
                    model = nn.Sequential(nn.Linear(dimensions, 8), nn.Tanh(), nn.Linear(8, 5))
                data, prep = arrays[dimensions]
                def checkpoint(epoch):
                    return out / f"{name}_{seed}_{int(weighted)}_{epoch}.pt"
                history = fit_model(model, data, cfg, seed, weighted, checkpoint)
                histories.append(history.assign(model=name, seed=seed, weighted=weighted))
                for epoch in cfg["epochs"]:
                    jobs.append((name, model, data, checkpoint(epoch), epoch, seed, weighted, history, prep,
                                 spec.resources() if spec else {}, dimensions))
    history = pd.concat(histories)
    history.to_csv(out / "training_history.csv", index=False)
    selection = (history.query("model in ['QNN-B', 'QNN-C', 'QNN-D'] and weighted")
                 .loc[lambda h: h.epoch.eq(max(cfg["epochs"]))].groupby("model").val_macro_f1.mean())
    best = selection.idxmax() if len(selection) else None
    write_json(out / "selection.json", {"variant": best, "selection_metric": "validation_macro_f1",
                                         "scores": selection.to_dict()})
    for name, model, data, path, epoch, seed, weighted, hist, prep, resources, dimensions in jobs:
        model.load_state_dict(torch.load(path, weights_only=True)["model"])
        pred, elapsed = predict(model, data["test"])
        y = data["test"][1]
        report = metrics(y, pred)
        ident = {"model": name, "seed": seed, "epoch": epoch, "weighted": weighted}
        predictions.append(pd.DataFrame(dict(ident, pr_id=frame.pr_id.iloc[split["test"]].to_numpy(),
                                             target=y, predicted=pred)))
        reports.append(dict(ident, **report))
        record = hist.query("epoch <= @epoch")
        summaries.append(dict(ident, macro_f1=report["macro_f1"], accuracy=report["accuracy"],
                              balanced_accuracy=report["macro_recall"], macro_precision=report["macro_precision"],
                              macro_recall=report["macro_recall"],
                              weighted_f1=report["classification_report"]["weighted avg"]["f1-score"],
                              inference_seconds=elapsed, checkpoint_bytes=path.stat().st_size,
                              training_seconds=record.seconds.sum(), forward_seconds=record.forward_seconds.sum(),
                              backward_seconds=record.backward_seconds.sum(), rss_mib=record.rss_mib.max(),
                              exact_statevectors_train_validation=int(record.exact_statevectors.iloc[-1]),
                              dimensions=dimensions, parameters=parameter_count(model), preprocess_seconds=prep,
                              **{k: resources[k] for k in ("qubits", "depth", "gates", "cx") if k in resources}))
    if mode == "comparison":
        data = arrays[4][0]
        x, y = data["fit"]
        xt, yt = data["test"]
        for name in ("Mayoritaria", "Logística"):
            start = perf_counter()
            reference = LogisticRegression(max_iter=1000).fit(x, y) if name == "Logística" else None
            fit_seconds = perf_counter() - start
            start = perf_counter()
            pred = reference.predict(xt) if reference else np.full(len(yt), np.bincount(y).argmax())
            elapsed = perf_counter() - start
            report = metrics(yt, pred)
            ident = dict(model=name, seed=42, epoch=max(cfg["epochs"]), weighted=True)
            reports.append(dict(ident, **report))
            predictions.append(pd.DataFrame(dict(ident, pr_id=frame.pr_id.iloc[split["test"]].to_numpy(),
                                                 target=yt, predicted=pred)))
            summaries.append(dict(ident, macro_f1=report["macro_f1"], accuracy=report["accuracy"],
                                  training_seconds=fit_seconds, inference_seconds=elapsed))
    table = pd.DataFrame(summaries)
    table.to_csv(out / "metrics.csv", index=False)
    pd.concat(predictions).to_csv(out / "predictions.csv", index=False)
    write_json(out / "reports.json", reports)
    _graphs(out, table, history)
    if mode == "scale":
        ax, save = figure(out, "scalability", "Qubits", "Tiempo de entrenamiento (s)")
        for dimensions, subset in table.groupby("dimensions"):
            ordered = subset.sort_values("qubits")
            ax.plot(ordered.qubits, ordered.training_seconds, marker="o", label=f"{dimensions} dimensiones")
        ax.legend()
        save()
    if mode == "comparison":
        _classification_figures(out, reports, max(cfg["epochs"]))
    if mode == "ablation":
        _sensitivity(out)
    return table.groupby(["model", "epoch", "weighted"]).macro_f1.agg(["mean", "std"])


def _sensitivity(out):
    rng = np.random.default_rng(21)
    values = torch.tensor(rng.uniform(-np.pi, np.pi, (16, 4)), dtype=torch.float32)
    rows = []
    maximum_error = 0.
    for seed in range(8):
        models = {key: ExactQuantum(variant(key), seed) for key in "ABCD"}
        with torch.no_grad():
            models["B"].weight.copy_(models["A"].weight[[0, 1, 2, 3, 4, 6]])
            maximum_error = max(maximum_error, float((models["A"](values) - models["B"](values)).abs().max()))
        for key, model in models.items():
            outputs = model(values).flatten()
            grad = torch.stack([torch.autograd.grad(v, model.weight, retain_graph=True)[0] for v in outputs])
            rows.extend((key, str(parameter), float(sensitivity))
                        for parameter, sensitivity in zip(model.spec.weights, grad.abs().amax(0)))
    tolerance = 2e-6
    table = pd.DataFrame(rows, columns=["variant", "parameter", "max_gradient"])
    table.to_csv(out / "sensitivity.csv", index=False)
    assert maximum_error <= tolerance
    active = table.groupby(["variant", "parameter"]).max_gradient.max().gt(tolerance).groupby(level=0).sum()
    write_json(out / "equivalence.json", {"max_abs_error": maximum_error, "tolerance": tolerance,
                                         "active_parameters": active.to_dict()})
    ax, save = figure(out, "sensitivity", "Variante y parámetro", "Máximo |gradiente|")
    maxima = table.groupby(["variant", "parameter"]).max_gradient.max()
    ax.bar([f"{a}/{b}" for a, b in maxima.index], maxima.values, color=COLORS["QNN"])
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    save()


def _classification_figures(out, reports, epoch):
    subset = [r for r in reports if r["epoch"] == epoch and r["weighted"]]
    for model in sorted({r["model"] for r in subset}):
        rows = [r for r in subset if r["model"] == model]
        ax, save = figure(out, f"confusion_{model}", "Predicción", "Etiqueta")
        matrix = np.mean([r["confusion_matrix"] for r in rows], axis=0)
        img = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(5), FAMILIES)
        ax.set_yticks(range(5), FAMILIES)
        ax.grid(False)
        ax.figure.colorbar(img, ax=ax)
        save()
    ax, save = figure(out, "class_f1", "Familia", "F1 medio")
    for model in sorted({r["model"] for r in subset}):
        scores = [[r["classification_report"][family]["f1-score"] for family in FAMILIES]
                  for r in subset if r["model"] == model]
        ax.plot(list(FAMILIES), np.mean(scores, axis=0), marker="o", label=model)
    ax.legend(fontsize=7, ncols=2)
    save()


def development_cv(root, out, cfg):
    """Paired neural validation within the real pilot, with independent test IDs removed."""
    settings, frame, fixed = experiment_data(root, cfg, out, real=True)
    dev = np.concatenate((fixed["fit"], fixed["validation"]))
    dev = np.sort(dev)
    groups = frame.repository.iloc[dev]
    labels = frame.label.iloc[dev]
    folds = StratifiedGroupKFold(3, shuffle=True, random_state=42)
    cv = {**cfg, "epochs": [min(30, max(cfg["epochs"]))]}
    seed = cfg["seeds"][0]
    names = ["ANN-8", "QNN-B", "QNN-D"]
    rows, assignments = [], []
    for fold, (fit, validation) in enumerate(folds.split(dev, labels, groups), 1):
        partitions = {"fit": dev[fit], "validation": dev[validation]}
        if frame.label.iloc[partitions["fit"]].nunique() != 5:
            raise ValueError(f"Fold {fold} sin representación de todas las clases de ajuste.")
        for part, ids in partitions.items():
            assignments.append(frame.iloc[ids][["pr_id", "repository", "label"]].assign(fold=fold, split=part))
        data, _, _ = features(settings, frame, partitions, 4)
        for name in names:
            set_seed(seed)
            model = (nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 5)) if name == "ANN-8"
                     else Hybrid(variant(name[-1]), seed))
            def checkpoint(epoch):
                return out / f"{name}_fold{fold}_{epoch}.pt"
            history = fit_model(model, data, cv, seed, True, checkpoint)
            pred, _ = predict(model, data["validation"])
            report = metrics(data["validation"][1], pred)
            rows.append({"fold": fold, "model": name, "seed": seed,
                         "epochs": max(cv["epochs"]), "macro_f1": report["macro_f1"],
                         "accuracy": report["accuracy"], "seconds": history.seconds.sum()})
    table = pd.DataFrame(rows)
    table.to_csv(out / "metrics.csv", index=False)
    pd.concat(assignments).to_csv(out / "folds.csv", index=False)
    return table.groupby("model").macro_f1.agg(["mean", "std"])
