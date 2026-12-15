"""Joint computational-basis measurements and frozen-model experiments."""
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from qiskit import qasm2, qasm3, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

from ..common import read_json, write_json
from ..training import metrics
from .core import COLORS, figure
from .quantum import Hybrid, variant


def observables_from_counts(counts, labels):
    """Single classical register, with q0 on the right."""
    total = sum(counts.values())
    if total <= 0 or any(len(bits) != len(labels[0]) or set(bits) - {"1", "0"} for bits in counts):
        raise ValueError("Se requiere un registro binario no vacío en orden Qiskit.")
    return [sum((-1) ** sum(bit == "1" and op == "Z" for bit, op in zip(bits, label)) * count
                for bits, count in counts.items()) / total for label in labels]


def backend(cx_rate=0., read_rate=0.):
    noise = NoiseModel()
    if cx_rate:
        noise.add_all_qubit_quantum_error(depolarizing_error(cx_rate, 2), ["cx"])
    if read_rate:
        noise.add_all_qubit_readout_error(ReadoutError([[1-read_rate, read_rate], [read_rate, 1-read_rate]]))
    return AerSimulator(method="density_matrix" if cx_rate else "statevector",
                        noise_model=noise, max_parallel_threads=1)


def prepare(model, inputs):
    start = perf_counter()
    spec = model.quantum.spec
    circuits = [spec.bind(row, model.quantum.weight.detach().numpy()) for row in inputs]
    for circuit in circuits:
        circuit.measure_all()
    bound = perf_counter() - start
    start = perf_counter()
    compiled = transpile(circuits, basis_gates=["ry", "rz", "cx"], optimization_level=0,
                         seed_transpiler=42)
    elapsed = perf_counter() - start
    if any(c.count_ops().get("cx", 0) != spec.resources()["cx"] for c in compiled):
        raise ValueError("Los CX transpilados no coinciden con las operaciones del modelo de ruido.")
    return compiled, bound, elapsed


def classify(model, values):
    with torch.no_grad():
        return model.head(torch.as_tensor(values, dtype=torch.float32)).argmax(1).numpy()


def evaluate_samples(model, compiled, engine, shots, seed):
    start = perf_counter()
    result = engine.run(compiled, shots=shots, seed_simulator=seed).result()
    execution = perf_counter() - start
    if not result.success:
        raise RuntimeError(str(result))
    start = perf_counter()
    counts = [result.get_counts(i) for i in range(len(compiled))]
    if any(sum(c.values()) != shots for c in counts):
        raise ValueError("Cantidad de mediciones incorrecta.")
    values = np.array([observables_from_counts(c, model.quantum.spec.observables) for c in counts])
    predicted = classify(model, values)
    return values, predicted, execution, perf_counter() - start


def source_data(root, cfg):
    path = root / "results"
    candidates = sorted(path.glob(f"ablation_{cfg['profile']}_*"), reverse=True)
    source = next((p for p in candidates if (p / "status.json").exists() and
                   read_json(p / "status.json")["status"] == "COMPLETADO"), None)
    if source is None:
        raise FileNotFoundError("Ejecuta primero el notebook 06 con este perfil.")
    config = read_json(source / "effective_config.json")
    with np.load(source / "evaluation_arrays.npz") as arrays:
        return source, config, arrays["x"], arrays["y"], arrays["ids"]


def load_frozen(source, config, key):
    seed = config["seeds"][0]
    checkpoint = source / f"QNN-{key}_{seed}_1_{max(config['epochs'])}.pt"
    model = Hybrid(variant(key), seed)
    model.load_state_dict(torch.load(checkpoint, weights_only=True)["model"])
    return model.eval()


def sample_suite(root, out, cfg, noise=False):
    source, config, x, y, ids = source_data(root, cfg)
    choice = read_json(source / "selection.json")["variant"][-1]
    write_json(out / "source.json", {"run_id": source.name, "dataset": "synthetic", "selected_variant": choice,
                                    "stability": "mean agreement > .95 and mean absolute F1 gap <= .02"})
    rows = []
    details = []
    levels = (0., .001, .005, .01, .02, .05) if cfg["profile"] != "smoke" else (0., .05)
    scenarios = [("cx", p, 0.) for p in levels] + [("readout", 0., p) for p in levels]
    scenarios += [("combined", p, p) for p in levels]
    for key in ("ABCD" if noise else choice):
        model = load_frozen(source, config, key)
        with torch.no_grad():
            exact = model.quantum(torch.from_numpy(x)).numpy()
        reference = classify(model, exact)
        exact_f1 = metrics(y, reference)["macro_f1"]
        configurations = [(scenario, cx, read, min(2048, max(cfg["shots"]))) for scenario, cx, read in scenarios
                          ] if noise else [("ideal_shots", 0., 0., shots) for shots in cfg["shots"]]
        for scenario, cx_rate, read_rate, shots in configurations:
            engine = backend(cx_rate, read_rate)
            circuits, assign, transpilation = prepare(model, x)
            for repeat in range(cfg["repeats"] if not noise else min(cfg["repeats"], 5)):
                sampled, predicted, execution, post = evaluate_samples(model, circuits, engine, shots, 1000+repeat)
                report = metrics(y, predicted)
                error = np.abs(sampled - exact)
                rows.append({"variant": key, "scenario": scenario, "cx_rate": cx_rate, "readout_rate": read_rate,
                             "seed": 1000+repeat, "shots": shots, "circuits": len(x), "jobs": 1,
                             "total_shots": shots*len(x), "mae": error.mean(), "max_error": error.max(),
                             "changed": int((predicted != reference).sum()),
                             "agreement": (predicted == reference).mean(), "exact_macro_f1": exact_f1,
                             "macro_f1": report["macro_f1"], "accuracy": report["accuracy"],
                             "abs_f1_gap": abs(report["macro_f1"]-exact_f1), "assign_seconds_shared": assign,
                             "transpile_seconds_shared": transpilation, "execute_seconds": execution,
                             "postprocess_seconds": post,
                             "depth": max(c.depth() for c in circuits), "cx": circuits[0].count_ops().get("cx", 0)})
                details.append(pd.DataFrame({"pr_id": ids, "variant": key, "scenario": scenario,
                                             "cx_rate": cx_rate, "readout_rate": read_rate, "shots": shots,
                                             "seed": 1000+repeat, "exact_prediction": reference,
                                             "sampled_prediction": predicted, "target": y}))
    table = pd.DataFrame(rows)
    table.to_csv(out / "metrics.csv", index=False)
    pd.concat(details).to_csv(out / "predictions.csv", index=False)
    factors = ["variant", "scenario", "cx_rate", "readout_rate", "shots"]
    summary = table.groupby(factors)[["mae", "macro_f1", "agreement", "abs_f1_gap", "execute_seconds"]].agg(
        ["mean", "std", "median"])
    summary.to_csv(out / "aggregate.csv")
    accepted = summary.loc[(summary[("agreement", "mean")] > .95) & (summary[("abs_f1_gap", "mean")] <= .02)]
    if not noise:
        write_json(out / "stability.json", {"minimum_accepted_shots": min(accepted.index.get_level_values("shots"))
                                           if len(accepted) else None, "exact_macro_f1": exact_f1})
    stored = pd.read_csv(out / "metrics.csv")
    for col in ("mae", "macro_f1", "agreement", "execute_seconds"):
        ax, save = figure(out, col, "Nivel de ruido artificial" if noise else "Shots por circuito", col)
        for (var, scenario), group in stored.groupby(["variant", "scenario"]):
            horizontal = group[["cx_rate", "readout_rate"]].max(axis=1) if noise else group.shots
            means = group.groupby(horizontal)[col].agg(["mean", "std"])
            ax.errorbar(means.index, means["mean"], yerr=means["std"].fillna(0), marker="o",
                        label=f"{var} {scenario}", color=COLORS["QNN"] if not noise else None)
        if not noise:
            ax.set_xscale("log", base=2)
        else:
            ax.legend(fontsize=6, ncols=3)
        save()
    return summary


def hardware(root, out, cfg):
    source, config, x, _, ids = source_data(root, cfg)
    key = "B"
    model = load_frozen(source, config, key)
    engine = backend()
    circuits, _, _ = prepare(model, x[:1])
    circuit = circuits[0]
    for serializer, version in [(qasm2, 2), (qasm3, 3)]:
        (out / f"one_sample.qasm{version}").write_text(serializer.dumps(circuit), encoding="utf-8")
    values, prediction, duration, _ = evaluate_samples(model, circuits, engine, max(cfg["shots"]), 42)
    write_json(out / "local_probe.json", {"checkpoint_run": source.name, "pr_id": str(ids[0]), "variant": key,
                                         "observables": dict(zip(model.quantum.spec.observables, values[0])),
                                         "prediction": int(prediction[0]), "seconds": duration})
    contents = [
        ("Aer", "Python local", "RY/RZ/CX y registro q1q0 probados", "Sí", "No aplica", "local_probe.json"),
        ("SpinQit", "Exportación QASM", "Importación y mapeo NMR por verificar", "No", "No", "Versión y SDK"),
        ("SpinQ Gemini", "Exportación QASM", "ZI/IZ requieren señal calibrada y orden verificado", "No", "No", "Modelo, SDK y acceso"),
        ("QRydDemo", "Exportación QASM", "Adaptar al formato y topología del backend", "No", "No", "Acceso y API"),
        ("IQM", "Exportación QASM", "Transpilar con el target de la estación", "No", "No", "Endpoint y acceso"),
        ("IBM Quantum", "Exportación QASM", "Transpilar ISA y fijar registro de SamplerV2", "No", "No", "Backend y acceso"),
    ]
    table = pd.DataFrame(contents, columns=["plataforma", "interfaz_preparada", "compatibilidad",
                                            "simulacion_comprobada", "hardware_comprobado", "evidencia_o_bloqueo"])
    table.to_csv(out / "platforms.csv", index=False)
    return table
