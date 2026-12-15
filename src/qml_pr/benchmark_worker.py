"""Un caso del benchmark en un proceso descartable, independiente de Jupyter."""
from __future__ import annotations

import argparse
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator


def stress_circuit(n_qubits, layers, seed):
    rng = np.random.default_rng(seed)
    circuit = QuantumCircuit(n_qubits)
    for layer in range(layers):
        for qubit in range(n_qubits):
            circuit.ry(float(rng.uniform(-np.pi, np.pi)), qubit)
            circuit.rz(float(rng.uniform(-np.pi, np.pi)), qubit)
        # Ángulos continuos y entrelazamiento: no limitarse a un GHZ/Clifford.
        for control in range(layer % 2, n_qubits - 1, 2):
            circuit.cx(control, control + 1)
        if n_qubits > 2:
            circuit.cx(n_qubits - 1, 0)
    circuit.measure_all()
    return circuit


def run_case(parameters):
    circuit = stress_circuit(parameters["n_qubits"], parameters["depth_layers"], parameters["seed"])
    simulator = AerSimulator(
        method="statevector", device="CPU", precision="double",
        enable_truncation=False, fusion_enable=False,
        max_parallel_threads=parameters["threads"], max_parallel_experiments=1,
        max_parallel_shots=1, max_memory_mb=parameters["memory_budget_mib"],
        statevector_parallel_threshold=12,
    )
    started = perf_counter()
    compiled = transpile(circuit, simulator, optimization_level=0, seed_transpiler=parameters["seed"])
    transpile_seconds = perf_counter() - started
    started = perf_counter()
    result = simulator.run(compiled, shots=parameters["shots"], seed_simulator=parameters["seed"]).result()
    simulate_seconds = perf_counter() - started
    if not result.success:
        raise RuntimeError(f"Aer no completó el circuito: {result.status}")
    counts = result.get_counts()
    if sum(counts.values()) != parameters["shots"]:
        raise AssertionError("Cantidad de shots incompleta.")
    metadata = result.results[0].metadata
    if metadata.get("num_qubits") != parameters["n_qubits"]:
        raise AssertionError(f"Aer simuló otro número de qubits: {metadata}")
    if metadata.get("method") != "statevector" or metadata.get("device") != "CPU":
        raise AssertionError("Aer cambió el método o dispositivo solicitado.")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux expresa ru_maxrss en KiB; macOS en bytes.
    peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    return {"n_qubits": circuit.num_qubits, "depth": compiled.depth(),
            "gate_count": int(sum(compiled.count_ops().values())),
            "cx_count": int(compiled.count_ops().get("cx", 0)),
            "transpile_seconds": transpile_seconds, "simulation_seconds": simulate_seconds,
            "worker_peak_rss_mib": peak_bytes / 2**20,
            "shots_obtained": int(sum(counts.values())),
            "backend_method": metadata["method"], "backend_device": metadata["device"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parameters", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    parameters = json.loads(args.parameters)
    try:
        result = run_case(parameters)
    except Exception as error:
        result = {"error": f"{type(error).__name__}: {error}"}
    Path(args.output).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
