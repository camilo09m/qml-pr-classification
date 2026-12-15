from pathlib import Path

import pandas as pd

from qml_pr import benchmark
from qml_pr.benchmark_worker import run_case

ROOT = Path(__file__).resolve().parents[1]


def test_memory_projection_skips_before_starting_worker(tmp_path, monkeypatch):
    config = benchmark.configure(ROOT, "rapido")
    config.update(memory_budget_mib=1)
    def forbidden(*args, **kwargs):
        raise AssertionError("No debe lanzarse un proceso que exceda la estimación.")
    monkeypatch.setattr(benchmark, "isolated_case", forbidden)
    result = benchmark.run_benchmark(ROOT, tmp_path, config)
    assert result.status.tolist() == ["omitido_memoria_estimada"]
    assert benchmark.summarize(result, config)["largest_completed_qubits"] is None


def test_incomplete_repetition_does_not_count_as_completed_capacity():
    config = benchmark.configure(ROOT, "capacidad")
    result = pd.DataFrame([
        {"qubits": 2, "status": "completado"}, {"qubits": 2, "status": "completado"},
        {"qubits": 3, "status": "completado"}, {"qubits": 3, "status": "timeout"},
    ])
    summary = benchmark.summarize(result, config)
    assert summary["largest_completed_qubits"] == 2
    assert summary["stop_reason"] == "timeout"


def test_worker_really_uses_requested_qubits_and_shots():
    result = run_case({"n_qubits": 4, "depth_layers": 3, "seed": 42,
                       "threads": 1, "shots": 128, "memory_budget_mib": 256})
    assert result["n_qubits"] == 4 and result["shots_obtained"] == 128
    assert result["backend_method"] == "statevector"
    assert result["backend_device"] == "CPU" and result["cx_count"] > 0


def test_real_worker_is_terminated_on_timeout():
    config = benchmark.configure(ROOT, "rapido")
    config["timeout_seconds"] = 0.001
    result = benchmark.isolated_case(ROOT, 4, config)
    assert result["status"] == "timeout"
    assert result["simulation_seconds"] is None
    assert result["wall_seconds"] < 5


def test_first_worker_error_stops_larger_sizes_and_saves_checkpoint(tmp_path, monkeypatch):
    config = benchmark.configure(ROOT, "rapido")
    attempted = []
    def fail(root, n, config, repeat):
        attempted.append(n)
        return {"qubits": n, "repeat": repeat + 1, "status": "error", "simulation_seconds": None,
                "peak_rss_mib": 100, "detail": "simulated failure"}
    monkeypatch.setattr(benchmark, "isolated_case", fail)
    result = benchmark.run_benchmark(ROOT, tmp_path, config)
    assert attempted == [2] and result.status.tolist() == ["error"]
    assert pd.read_csv(tmp_path / "measurements.csv").status.tolist() == ["error"]
