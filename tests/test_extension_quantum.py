import numpy as np
import pytest
import torch
from qiskit.quantum_info import Statevector, SparsePauliOp

from qml_pr.experiments.quantum import ExactQuantum, scaled, variant


@pytest.mark.parametrize("spec", [variant(key) for key in "ABCD"] + [scaled(8, 4), scaled(4, 8)])
def test_batched_forward_matches_qiskit_and_has_finite_gradient(spec):
    model = ExactQuantum(spec, 42)
    inputs = torch.tensor(np.random.default_rng(81).uniform(-3, 3, (12, len(spec.inputs))), dtype=torch.float32)
    observed = model(inputs)
    reference = []
    for x in inputs.numpy():
        state = Statevector.from_instruction(spec.bind(x, model.weight.detach().numpy()))
        reference.append([state.expectation_value(SparsePauliOp(label)).real for label in spec.observables])
    np.testing.assert_allclose(observed.detach(), reference, atol=2e-6)
    observed.square().sum().backward()
    assert torch.isfinite(model.weight.grad).all()
    assert model.weight.grad.abs().max() > 0


def test_equivalence_and_inactive_terms():
    rng = np.random.default_rng(15)
    a, b = (ExactQuantum(variant(key), 42) for key in "AB")
    x = torch.from_numpy(rng.normal(size=(32, 4)).astype("float32"))
    for _ in range(10):
        weights = torch.from_numpy(rng.normal(size=8).astype("float32"))
        with torch.no_grad():
            a.weight.copy_(weights)
            b.weight.copy_(weights[[0, 1, 2, 3, 4, 6]])
        torch.testing.assert_close(a(x), b(x), atol=2e-6, rtol=0)
    a(x).sum().backward()
    assert a.weight.grad[[5, 7]].abs().max() < 2e-6
