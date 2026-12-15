"""Entrenamiento, métricas, evaluación con shots y CV sin tocar el test fijo."""
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import torch
from qiskit import transpile
from qiskit_aer import AerSimulator
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

from .data import FAMILIES, preprocess
from .models import ClassicalMLP, QuantumClassifier, build_circuit, parameter_count


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def train(model, inputs, targets, config):
    x, y = torch.as_tensor(inputs), torch.as_tensor(targets)
    weights = compute_class_weight("balanced", classes=np.arange(5), y=targets)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    generator = torch.Generator().manual_seed(config["seed"])
    history, started = [], perf_counter()
    process = psutil.Process()
    model.train()
    for epoch in range(config["epochs"]):
        epoch_started = perf_counter()
        order = torch.randperm(len(x), generator=generator)
        loss_sum, total_weight = 0.0, 0.0
        for batch in order.split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x[batch]), y[batch])
            if not torch.isfinite(loss):
                raise RuntimeError("Pérdida no finita.")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError("Gradiente no finito.")
            optimizer.step()
            batch_weight = float(criterion.weight[y[batch]].sum())
            loss_sum += loss.item() * batch_weight
            total_weight += batch_weight
        history.append({"epoch": epoch + 1, "loss": loss_sum / total_weight,
                        "seconds": perf_counter() - epoch_started,
                        "process_rss_mib_after_epoch": process.memory_info().rss / 2**20})
    return pd.DataFrame(history), perf_counter() - started


def metrics(targets, predictions):
    labels = np.arange(5)
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, labels=labels, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(targets, predictions, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(targets, predictions, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(targets, predictions, labels=labels).tolist(),
        "classification_report": classification_report(targets, predictions, labels=labels,
                                                        target_names=list(FAMILIES), output_dict=True, zero_division=0),
    }


def evaluate(model, inputs, targets):
    model.eval()
    started = perf_counter()
    with torch.no_grad():
        probabilities = torch.softmax(model(torch.as_tensor(inputs)), dim=1).numpy()
    duration = perf_counter() - started
    predictions = probabilities.argmax(axis=1)
    report = metrics(targets, predictions)
    report.update(inference_seconds=duration, seconds_per_pr=duration / len(inputs),
                  trainable_parameters=parameter_count(model))
    return report, predictions, probabilities


def sampled_inference(model, inputs, targets, shots, seed):
    """Z de ambos qubits se obtiene de un único circuito medido por PR."""
    circuit, x, theta, _ = build_circuit()
    frozen = model.quantum.weight.detach().numpy()
    started = perf_counter()
    measured = []
    for values in inputs:
        bound = circuit.assign_parameters({**dict(zip(x, values)), **dict(zip(theta, frozen))})
        bound.measure_all()
        measured.append(bound)
    backend = AerSimulator(method="statevector", device="CPU", precision="double",
                           max_parallel_threads=1)
    compiled = transpile(measured, backend, optimization_level=1, seed_transpiler=seed)
    result = backend.run(compiled, shots=shots, seed_simulator=seed).result()
    if not result.success:
        raise RuntimeError(str(result))
    expectations = []
    for index in range(len(compiled)):
        counts = result.get_counts(index)
        total = sum(counts.values())
        if total != shots:
            raise AssertionError("No se obtuvieron todos los shots solicitados.")
        # bits = q1q0; conservar el orden de observables [ZI, IZ].
        expectations.append([sum((1 if bits[0] == "0" else -1) * count for bits, count in counts.items()) / total,
                             sum((1 if bits[1] == "0" else -1) * count for bits, count in counts.items()) / total])
    expectations = np.asarray(expectations, dtype=np.float32)
    with torch.no_grad():
        probs = torch.softmax(model.head(torch.from_numpy(expectations)), dim=1).numpy()
    duration = perf_counter() - started
    predictions = probs.argmax(axis=1)
    report = metrics(targets, predictions)
    report.update(shots=shots, circuits=len(compiled), total_shots=shots * len(compiled),
                  inference_seconds=duration, seconds_per_pr=duration / len(inputs),
                  timing_scope="binding + transpilation + simulation + classical head")
    return report, predictions, probs, expectations


def cross_validate(frame, train_indices, config):
    """Cinco pliegues sobre los 215 PRs: reconstruye todo el pipeline por pliegue."""
    development = frame.iloc[train_indices].reset_index(drop=True)
    splitter = StratifiedKFold(n_splits=config["cv_folds"], shuffle=True, random_state=config["seed"])
    rows = []
    for fold, (fit, validation) in enumerate(splitter.split(development, development.label), 1):
        _, x_train, x_val, y_train, y_val = preprocess(development, fit, validation, config)
        for name, factory in [("ANN", ClassicalMLP), ("QNN", lambda: QuantumClassifier(config["seed"]))]:
            set_seed(config["seed"])
            model = factory()
            _, train_seconds = train(model, x_train, y_train, config)
            report, _, _ = evaluate(model, x_val, y_val)
            rows.append({"fold": fold, "model": name, "macro_f1": report["macro_f1"],
                         "accuracy": report["accuracy"], "train_seconds": train_seconds})
    return pd.DataFrame(rows)
