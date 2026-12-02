"""Test the exactness of differentiation-based routines on higher-order problems."""

from probdiffeq import probdiffeq
from probdiffeq.backend import np, ode, testing


def load_van_der_pol_with_solution():
    """Load the Van der Pol second-order problem with a precomputed reference solution."""
    vf, (u0, du0), (t0, _) = ode.ivp_van_der_pol_2nd()

    path = "./tests/test_probdiffeq/test_jetexpand/data/van_der_pol_second_solution.npy"
    solution = np.load(path)
    return (probdiffeq.ode_order_two(vf), (u0, du0), t0), solution


@testing.parametrize(
    "jetexpand_factory",
    [probdiffeq.jetexpand_ode_via_jvp, probdiffeq.jetexpand_ode_padded_scan],
)
@testing.parametrize("num", [0, 1, 4])
def test_higher_order_ode_jetexpand_matches_reference(jetexpand_factory, num):
    """Assert that the higher-order jet expansion matches the precomputed reference."""
    (f, (u0, du0), t0), solution = load_van_der_pol_with_solution()
    jetexpand = jetexpand_factory(num=num)

    derivatives, _ = jetexpand(f, (u0, du0), t=t0)
    assert len(derivatives) == num + 2
    assert testing.allclose(derivatives, list(solution[: len(derivatives)]))
