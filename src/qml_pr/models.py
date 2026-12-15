"""ANN y circuito QNN del Listing 2 del informe, con primitivas Qiskit V2."""
import numpy as np
import torch
from torch import nn
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.neural_networks import EstimatorQNN


def build_circuit():
    x, theta = ParameterVector("x", 4), ParameterVector("theta", 8)
    circuit = QuantumCircuit(2, name="qnn_pr_2q")
    circuit.ry(x[0], 0)
    circuit.rz(x[2], 0)
    circuit.ry(x[1], 1)
    circuit.rz(x[3], 1)
    circuit.cx(0, 1)
    for k in (0, 4):
        circuit.ry(theta[k], 0)
        circuit.rz(theta[k + 1], 0)
        circuit.ry(theta[k + 2], 1)
        circuit.rz(theta[k + 3], 1)
        circuit.cx(0, 1)
    # En Qiskit, el carácter derecho actúa sobre q0: ZI mide q1 e IZ mide q0.
    observables = [SparsePauliOp("ZI"), SparsePauliOp("IZ")]
    return circuit, x, theta, observables


def make_qnn(seed=42):
    circuit, inputs, weights, observables = build_circuit()
    return EstimatorQNN(circuit=circuit, observables=observables,
                        input_params=list(inputs), weight_params=list(weights),
                        estimator=StatevectorEstimator(default_precision=0.0, seed=seed),
                        default_precision=0.0, input_gradients=True)


class ClassicalMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(4, 2)
        self.out = nn.Linear(2, 5)

    def forward(self, inputs):
        return self.out(torch.tanh(self.hidden(inputs)))


class QuantumClassifier(nn.Module):
    def __init__(self, seed=42):
        super().__init__()
        initial = np.random.default_rng(seed).uniform(-0.5, 0.5, size=8)
        self.quantum = TorchConnector(make_qnn(seed), initial_weights=initial)
        self.head = nn.Linear(2, 5)

    def forward(self, inputs):
        return self.head(self.quantum(inputs))


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
