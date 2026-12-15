"""Convert documented backend representations after a two-qubit probe."""
import math

from .aer import observables_from_counts


def spinq_probabilities(values, observables):
    """SpinQit returns q0 first; use calibrated probabilities, not sampled readings."""
    if not values or any(not math.isfinite(p) or p < 0 for p in values.values()):
        raise ValueError("Se requieren probabilidades de base computacional calibradas.")
    if not math.isclose(sum(values.values()), 1., abs_tol=1e-5):
        raise ValueError("Las probabilidades deben sumar uno.")
    return observables_from_counts({bits[::-1]: probability for bits, probability in values.items()}, observables)


def bound_probe(path, backend):
    """Compile a bound QASM 2 probe for an explicitly supplied Qiskit backend."""
    from qiskit import qasm2, transpile
    circuit = qasm2.load(path)
    if circuit.num_qubits != 2 or circuit.num_clbits != 2 or len(circuit.cregs) != 1:
        raise ValueError("Se requiere circuito de dos qubits y un registro de dos bits.")
    return transpile(circuit, backend=backend, optimization_level=0, seed_transpiler=42)
