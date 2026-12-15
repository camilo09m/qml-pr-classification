"""Medición creciente de statevector con presupuesto de RAM y tiempo por proceso."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter, sleep

import pandas as pd
import psutil

from .common import machine_info, read_json, write_json

MIB = 2**20


def state_bytes(n_qubits, method="statevector", precision="double"):
    if method not in {"statevector", "density_matrix"} or precision not in {"double", "single"}:
        raise ValueError("Método o precisión no soportados para la estimación.")
    bytes_per_complex = 16 if precision == "double" else 8
    exponent = n_qubits if method == "statevector" else 2 * n_qubits
    return bytes_per_complex * 2**exponent


def configure(root, profile="capacidad"):
    config = read_json(Path(root) / "configs/benchmark.json")
    if profile not in config["profiles"]:
        raise ValueError("Selecciona el perfil rapido o capacidad.")
    config.update(config["profiles"][profile])
    config["profile"] = profile
    effective = machine_info()["effective_available_bytes"]
    config["memory_budget_mib"] = int(min(config["memory_budget_mib"], effective * config["memory_fraction"] / MIB))
    config["threads"] = min(config["threads"], psutil.cpu_count() or 1)
    return config


def memory_projection(n_qubits, config):
    return (state_bytes(n_qubits) * config["memory_safety_factor"] / MIB
            + config["baseline_reserve_mib"])


def memory_table(config):
    rows = []
    for n in range(config["min_qubits"], config["max_qubits"] + 1):
        rows.append({"qubits": n,
                     "statevector_mib": state_bytes(n) / MIB,
                     "density_matrix_mib": state_bytes(n, "density_matrix") / MIB,
                     "projected_process_mib": memory_projection(n, config),
                     "within_budget": memory_projection(n, config) <= config["memory_budget_mib"]})
    return pd.DataFrame(rows)


def _rss_tree(process):
    total = 0
    try:
        family = [process, *process.children(recursive=True)]
    except psutil.Error:
        return 0
    for child in family:
        try:
            total += child.memory_info().rss
        except psutil.Error:
            continue
    return total


def _stop(process):
    # El worker no crea procesos, pero también cerramos descendientes si aparecen.
    try:
        for child in psutil.Process(process.pid).children(recursive=True):
            try:
                child.kill()
            except psutil.Error:
                pass
    except psutil.Error:
        pass
    if process.poll() is None:
        process.kill()
    process.wait(timeout=5)


def isolated_case(root, n_qubits, config, repeat=0):
    parameters = {key: config[key] for key in ["depth_layers", "seed", "threads", "shots", "memory_budget_mib"]}
    parameters.update(n_qubits=n_qubits, seed=config["seed"] + n_qubits)
    # Repeticiones del mismo circuito/semilla para medir variación de tiempo.
    row = {"qubits": n_qubits, "repeat": repeat + 1, "status": "error",
           "statevector_mib": state_bytes(n_qubits) / MIB,
           "projected_process_mib": memory_projection(n_qubits, config),
           "simulation_seconds": None, "peak_rss_mib": None}
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(root) / "src") + os.pathsep + env.get("PYTHONPATH", "")
    for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        env[name] = str(config["threads"])
    with tempfile.TemporaryDirectory(prefix="qml-benchmark-") as directory:
        output = Path(directory) / "output.json"
        errors = Path(directory) / "stderr.txt"
        command = [sys.executable, "-m", "qml_pr.benchmark_worker", "--parameters",
                   json.dumps(parameters), "--output", str(output)]
        started, peak = perf_counter(), 0
        with errors.open("w") as error_stream:
            process = subprocess.Popen(command, env=env, cwd=root, stdout=subprocess.DEVNULL, stderr=error_stream)
            try:
                monitored = psutil.Process(process.pid)
                while process.poll() is None:
                    peak = max(peak, _rss_tree(monitored))
                    if peak > config["memory_budget_mib"] * MIB:
                        row["status"] = "limite_ram"
                        row["detail"] = "El proceso superó el presupuesto de RSS observado."
                        _stop(process)
                        break
                    if perf_counter() - started > config["timeout_seconds"]:
                        row["status"] = "timeout"
                        row["detail"] = "Se agotó el tiempo del proceso, incluidas importaciones y compilación."
                        _stop(process)
                        break
                    sleep(config["poll_seconds"])
            finally:
                if process.poll() is None:
                    _stop(process)
        row["wall_seconds"] = perf_counter() - started
        row["peak_rss_mib"] = peak / MIB
        if row["status"] in {"limite_ram", "timeout"}:
            return row
        if process.returncode != 0 or not output.exists():
            row["detail"] = f"exit_code={process.returncode}: " + errors.read_text()[-2000:]
            return row
        payload = json.loads(output.read_text())
        if "error" in payload:
            row["detail"] = payload["error"]
            return row
        row.update(payload)
        row["peak_rss_mib"] = max(row["peak_rss_mib"], payload["worker_peak_rss_mib"])
        if row["peak_rss_mib"] > config["memory_budget_mib"]:
            row.update(status="limite_ram", detail="El pico RSS del worker excedió el presupuesto entre muestras.")
        else:
            row["status"] = "completado"
        return row


def run_benchmark(root, destination, config):
    if config["method"] != "statevector" or config["device"] != "CPU" or config["precision"] != "double":
        raise ValueError("Este benchmark mide statevector CPU double; la tabla density_matrix es solo teórica.")
    if not (0 < config["memory_fraction"] <= 0.5) or config["memory_safety_factor"] < 1:
        raise ValueError("Usa una fracción de memoria en (0, 0.5] y factor de seguridad >= 1.")
    if not (1 <= config["min_qubits"] <= config["max_qubits"] <= 40):
        raise ValueError("Rango de qubits inválido.")
    if min(config["step"], config["repeats"], config["timeout_seconds"], config["shots"], config["threads"]) <= 0:
        raise ValueError("Pasos, repeticiones, shots, hilos y timeout deben ser positivos.")
    rows = []
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "config.json", config)
    for n in range(config["min_qubits"], config["max_qubits"] + 1, config["step"]):
        # Revalidar RAM disponible antes de cada tamaño: otras aplicaciones pueden consumirla.
        effective_budget = min(config["memory_budget_mib"],
                               machine_info()["effective_available_bytes"] * config["memory_fraction"] / MIB)
        if memory_projection(n, config) > effective_budget:
            rows.append({"qubits": n, "repeat": 0, "status": "omitido_memoria_estimada",
                         "statevector_mib": state_bytes(n) / MIB,
                         "projected_process_mib": memory_projection(n, config),
                         "simulation_seconds": None, "peak_rss_mib": None,
                         "detail": "Estimación + reserva supera el presupuesto disponible; no se ejecutó."})
            pd.DataFrame(rows).to_csv(destination / "measurements.csv", index=False)
            print(f"{n} qubits: detenido por presupuesto de memoria estimada.", flush=True)
            break
        case_config = {**config, "memory_budget_mib": math.floor(effective_budget)}
        stop = False
        for repeat in range(config["repeats"]):
            row = isolated_case(root, n, case_config, repeat)
            rows.append(row)
            pd.DataFrame(rows).to_csv(destination / "measurements.csv", index=False)
            duration = row.get("simulation_seconds")
            duration_text = f"{duration:.3f} s" if duration is not None else "sin simulación completa"
            print(f"{n:2d} qubits | repetición {repeat + 1} | {row['status']} | {duration_text}", flush=True)
            if row["status"] != "completado":
                stop = True
                break
        if stop:
            break
    return pd.DataFrame(rows)


def summarize(measurements, config):
    passed = []
    for qubits, group in measurements.groupby("qubits"):
        if len(group) == config["repeats"] and group.status.eq("completado").all():
            passed.append(int(qubits))
    limit = max(passed) if passed else None
    stopped = measurements.loc[measurements.status.ne("completado")]
    stop_reason = str(stopped.iloc[-1].status) if len(stopped) else "max_qubits_configurado"
    message = (f"El dispositivo simuló al menos {limit} qubits para este circuito, método y presupuesto."
               if limit is not None else "Ningún tamaño completó todas las repeticiones configuradas.")
    return {"largest_completed_qubits": limit, "stop_reason": stop_reason,
            "profile": config["profile"], "method": config["method"], "device": config["device"],
            "memory_budget_mib": config["memory_budget_mib"],
            "repeats_required": config["repeats"], "interpretation": message,
            "scope": "Límite observado de simulación clásica para esta carga, sin medir qubits físicos ni entrenamiento QNN."}
