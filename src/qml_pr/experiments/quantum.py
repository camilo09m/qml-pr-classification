"""Qiskit circuit specifications and batched differentiable statevector evaluation."""
from dataclasses import dataclass

import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from torch import nn

from ..models import build_circuit


@dataclass
class CircuitSpec:
    circuit: QuantumCircuit
    inputs: list
    weights: list
    observables: list

    def bind(self, values, weights):
        return self.circuit.assign_parameters(dict(zip(self.inputs + self.weights, [*values, *weights], strict=True)))

    def resources(self):
        return {"qubits": self.circuit.num_qubits, "depth": self.circuit.depth(),
                "gates": self.circuit.size(), "cx": self.circuit.count_ops().get("cx", 0),
                "quantum_parameters": len(self.weights), "observables": self.observables}


def variant(name):
    original, inputs, weights, observables = build_circuit()
    if name not in ("A", "B", "C", "D"):
        raise ValueError(name)
    circuit = original.copy_empty_like()
    for item in original.data:
        if name != "A" and any(p in (weights[5], weights[7]) for p in item.operation.params):
            continue
        if name == "C" and item.operation.name == "cx":
            continue
        circuit.append(item.operation, [original.find_bit(q).index for q in item.qubits])
    return CircuitSpec(circuit, list(inputs), [p for p in weights if p in circuit.parameters],
                       [op.paulis[0].to_label() for op in observables] + (["ZZ"] if name == "D" else []))


def scaled(qubits, dimensions):
    if (qubits, dimensions) == (2, 4):
        return variant("B")
    circuit = QuantumCircuit(qubits)
    x = list(ParameterVector("x", dimensions))
    w = list(ParameterVector("w", 2 * qubits + 2))
    for i, p in enumerate(x):
        (circuit.ry if i < qubits else circuit.rz)(p, i % qubits)
    for i in range(qubits):
        circuit.ry(w[i], i)
        circuit.rz(w[qubits + i], i)
    for i in range(qubits - 1):
        circuit.cx(i, i + 1)
    circuit.ry(w[-2], 0)
    circuit.ry(w[-1], qubits - 1)
    for i in reversed(range(qubits - 1)):
        circuit.cx(i + 1, i)
    return CircuitSpec(circuit, x, w, ["Z" + "I" * (qubits - 1), "I" * (qubits - 1) + "Z"])


class ExactQuantum(nn.Module):
    """Little-endian, batched exact statevectors. Gradients use Torch reverse mode."""

    def __init__(self, spec, seed):
        super().__init__()
        self.spec = spec
        n = spec.circuit.num_qubits
        basis = torch.arange(2**n)
        signs = [[(-1) ** sum(int(bits) for bits, op in zip(f"{i:0{n}b}", label) if op == "Z")
                  for i in range(2**n)] for label in spec.observables]
        self.register_buffer("signs", torch.tensor(signs, dtype=torch.float32).T, persistent=False)
        self.weight = nn.Parameter(torch.from_numpy(
            np.random.default_rng(seed).uniform(-.5, .5, len(spec.weights)).astype("float32")))
        operations = []
        for index, item in enumerate(spec.circuit.data):
            qubits = [spec.circuit.find_bit(q).index for q in item.qubits]
            name = item.operation.name
            if name == "cx":
                permutation = basis ^ (((basis >> qubits[0]) & 1) << qubits[1])
                self.register_buffer(f"cx_{index}", permutation, persistent=False)
                operations.append((name, f"cx_{index}", None, False))
                continue
            parameter = item.operation.params[0]
            trainable = parameter in spec.weights
            angle_index = (spec.weights if trainable else spec.inputs).index(parameter)
            operations.append((name, 2**qubits[0], angle_index, trainable))
        self.operations = operations
        self.evaluations = 0

    def forward(self, features):
        self.evaluations += len(features)
        state = torch.zeros((len(features), self.signs.shape[0]), dtype=torch.complex64, device=features.device)
        state[:, 0] = 1
        for gate, stride, index, trainable in self.operations:
            if gate == "cx":
                state = state[:, getattr(self, stride)]
                continue
            angle = self.weight[index] if trainable else features[:, index]
            angle = angle.reshape(-1, 1, 1) / 2
            view = state.reshape(len(features), -1, 2, stride)
            lo, hi = view[:, :, 0, :], view[:, :, 1, :]
            if gate == "ry":
                cos, sin = angle.cos(), angle.sin()
                low, high = cos * lo - sin * hi, sin * lo + cos * hi
            elif gate == "rz":
                phase = torch.exp(1j * angle)
                low, high = phase.conj() * lo, phase * hi
            else:
                raise ValueError(gate)
            state = torch.stack((low, high), dim=2).flatten(1)
        return state.abs().square() @ self.signs


class Hybrid(nn.Module):
    def __init__(self, spec, seed, classes=5):
        super().__init__()
        self.quantum = ExactQuantum(spec, seed)
        self.head = nn.Linear(len(spec.observables), classes)

    def forward(self, features):
        return self.head(self.quantum(features))
