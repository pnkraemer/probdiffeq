"""Test the exactness of differentiation-based routines on first-order problems."""

from probdiffeq import probdiffeq
from probdiffeq.backend import np, ode, testing
from probdiffeq.backend.typing import Callable


def load_three_body_with_solution():
    """Load the three-body first-order problem with a precomputed reference solution."""
    vf, (u0,), (t0, _) = ode.ivp_three_body_1st()

    solution = np.load(
        "./tests/test_probdiffeq/test_jetexpand/data/three_body_first_solution.npy"
    )
    return (probdiffeq.ode(vf), (u0,), {"t": t0}), solution


parametrize_jetexpand_factory = testing.parametrize(
    "jetexpand_factory",
    [
        probdiffeq.jetexpand_ode_via_jvp,
        probdiffeq.jetexpand_ode_padded_scan,
        probdiffeq.jetexpand_ode_unroll,
    ],
)


@parametrize_jetexpand_factory
@testing.parametrize("num", [0, 1, 4])
def test_approximation_identical_to_reference_odejet(
    jetexpand_factory: Callable, num
) -> None:
    """Assert that the jet expansion matches the precomputed reference for the three-body problem."""
    (f, init, vf_kwargs), solution = load_three_body_with_solution()
    jetexpand = jetexpand_factory(num=num)

    derivatives, _ = jetexpand(f, init, **vf_kwargs)
    assert len(derivatives) == num + 1
    assert testing.allclose(derivatives, list(solution[: len(derivatives)]))


@testing.parametrize("num_doublings", [0, 1, 2])
def test_approximation_identical_to_reference_doubling(num_doublings) -> None:
    """Separately test the doubling-function, because its API is different."""
    (f, init, vf_kwargs), solution = load_three_body_with_solution()

    expand = probdiffeq.jetexpand_ode_doubling_unroll(num_doublings=num_doublings)
    derivatives, _ = expand(f, init, **vf_kwargs)
    assert len(derivatives) == np.sum(2 ** np.arange(0, num_doublings + 1))
    assert testing.allclose(derivatives, list(solution[: len(derivatives)]))


@parametrize_jetexpand_factory
@testing.parametrize("num", [0, 1, 4])
def test_raises_error_for_non_ode_input(jetexpand_factory: Callable, num) -> None:
    """Assert that a raw function without the ode decorator raises a TypeError."""
    jetexpand = jetexpand_factory(num=num)

    def f(y, /, *, t):
        del t
        return y

    with testing.raises(TypeError, match="Expected type"):
        jetexpand(f, (1.0,), t=0.0)
