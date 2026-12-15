from qiskit import QuantumCircuit
import pytest

from qml_pr.experiments.aer import backend, observables_from_counts


def test_counts_endianness_and_parity():
    assert observables_from_counts({"01": 10}, ["ZI", "IZ", "ZZ"]) == [1, -1, -1]
    assert observables_from_counts({"00": 5, "11": 5}, ["ZI", "IZ", "ZZ"]) == [0, 0, 1]
    with pytest.raises(ValueError):
        observables_from_counts({}, ["IZ"])


def test_cx_noise_and_readout_affect_measurement():
    circuit = QuantumCircuit(2, 2)
    circuit.cx(0, 1)
    circuit.measure(range(2), range(2))
    clean = backend().run(circuit, shots=512, seed_simulator=3).result().get_counts()
    depolarized = backend(cx_rate=.5).run(circuit, shots=512, seed_simulator=3).result().get_counts()
    flipped = backend(read_rate=1.).run(circuit, shots=512, seed_simulator=3).result().get_counts()
    assert clean == {"00": 512}
    assert depolarized["00"] < 400
    assert flipped == {"11": 512}


def test_spinq_probabilities_distinguish_qubit_order():
    from qml_pr.experiments.portability import spinq_probabilities
    assert spinq_probabilities({"10": 1.}, ["ZI", "IZ", "ZZ"]) == [1., -1., -1.]
    with pytest.raises(ValueError):
        spinq_probabilities({"10": .1}, ["ZI"])


def test_bound_probe_roundtrips_qasm_and_compiles_for_aer(tmp_path):
    from qiskit import qasm2
    from qml_pr.experiments.portability import bound_probe
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.measure(range(2), range(2))
    path = tmp_path / "probe.qasm"
    qasm2.dump(circuit, path)
    engine = backend()
    compiled = bound_probe(path, engine)
    counts = engine.run(compiled, shots=16, seed_simulator=21).result().get_counts()
    assert counts == {"01": 16}
