"""Assert that all jet-linearisation constraints are correct."""

from probdiffeq import probdiffeq
from probdiffeq.backend import linalg, np, structs, testing
from probdiffeq.backend.typing import Array, Callable, Literal


@structs.dataclass
class ResidualProblem:
    """Different APIs for one and the same residual-finding problem.

    Its purpose is to enable different jet-constraints to solve the same
    problem but work with different residuals.
    """

    residual: Callable
    residual_algebraic: Callable
    residual_differential: Callable
    ode_vf: Callable
    t0: float
    u0: Array


def residual_problem_sir() -> ResidualProblem:
    """Construct the SIR model as a ResidualProblem with ODE and DAE residuals."""

    def residual(u, du, /, *, t):
        linear = imex_linear(u, du, t=t)
        nonlinear = imex_nonlinear(u, du, t=t)
        return linear + nonlinear

    def imex_linear(u, du, /, *, t):
        del t
        del u
        return du

    def imex_nonlinear(u, du, /, *, t):
        del du
        return -vf(u, t=t)

    def vf(y, /, *, t):
        del t
        # infection and recovery rates
        beta, gamma = 2.0, 0.5

        # 'noqa' because "I" is unambiguous in an SIR model...
        S, I, _R = y  # noqa: E741

        # Dynamics
        f0 = -beta * S * I
        f1 = beta * S * I - gamma * I
        f2 = gamma * I
        return np.stack([f0, f1, f2])

    def dae_algebraic(u, /, *, t):
        del t
        N = 1.0  # total population
        return u[0] + u[1] + u[2] - N

    def dae_differential(u, du, /, *, t):
        del t
        beta, gamma = 2.0, 0.5
        S, I, _R = u  # noqa: E741 ("I" is a good variable name in an SIR model)

        f0 = -beta * S * I
        f1 = beta * S * I - gamma * I

        F1 = du[0] - f0
        F2 = du[1] - f1

        return np.stack([F1, F2])

    u0 = np.asarray([0.99, 0.01, 0.0])
    t0 = 0.0
    return ResidualProblem(
        residual=residual,
        residual_differential=dae_differential,
        residual_algebraic=dae_algebraic,
        ode_vf=vf,
        t0=t0,
        u0=u0,
    )


def jetexpand_true_tcoeffs(residual: ResidualProblem, *, num: int) -> list:
    """Compute expected jet expansion coefficients via the ODE vector field."""

    @probdiffeq.ode
    def vf(y, /, *, t):
        return residual.ode_vf(y, t=t)

    jetexpand = probdiffeq.jetexpand_ode_padded_scan(num=num)
    coeffs, _ = jetexpand(vf, [residual.u0], t=residual.t0)
    return coeffs


def constraint_jet_lift_dae(
    residual: ResidualProblem, ssm, lift_by: int | Literal["max"], num_tcoeffs
):
    """Use the DAE residual with separate differential and algebraic parts."""
    taylor_point = probdiffeq.taylor_point_maximum_a_posteriori()
    differential = probdiffeq.residual_velocity(residual.residual_differential)
    algebraic = probdiffeq.residual_position(residual.residual_algebraic)

    if lift_by == "max":
        differential = differential.jet_lift_max(num_tcoeffs=num_tcoeffs)
        algebraic = algebraic.jet_lift_max(num_tcoeffs=num_tcoeffs)
    else:
        differential = differential.jet_lift(lift_by=lift_by)
        algebraic = algebraic.jet_lift(lift_by=lift_by + 1)

    residual_stack = probdiffeq.residual_from_stack(differential, algebraic)
    return ssm.constraint_residual(residual_stack, taylor_point=taylor_point)


def constraint_jet_lift_implicit(
    residual: ResidualProblem, ssm, lift_by: int | Literal["max"], num_tcoeffs
):
    """Use the implicit residual formulation."""
    taylor_point = probdiffeq.taylor_point_maximum_a_posteriori()
    implicit = probdiffeq.residual_velocity(residual.residual)

    if lift_by == "max":
        implicit = implicit.jet_lift_max(num_tcoeffs=num_tcoeffs)
    else:
        implicit = implicit.jet_lift(lift_by=lift_by)

    return ssm.constraint_residual(implicit, taylor_point=taylor_point)


parametrize_constraint_factory = testing.parametrize(
    "constraint_factory", [constraint_jet_lift_dae, constraint_jet_lift_implicit]
)


@parametrize_constraint_factory
@testing.parametrize("lift_by", [0, 1, 2, "max"])
def test_jet_lift_with_taylor_map_yields_true_tcoeffs(
    constraint_factory: Callable, lift_by: int | Literal["max"]
):
    """Assert that posterior linearisation + jet-lifted residuals recover jet expansions."""
    residual = residual_problem_sir()
    derivatives = 5
    true_tcoeffs = jetexpand_true_tcoeffs(residual, num=derivatives)

    ssm = probdiffeq.state_space_model_dense()
    iwp = ssm.prior_wiener_integrated([residual.u0], diffuse_derivatives=derivatives)

    constraint = constraint_factory(
        residual, ssm=ssm, lift_by=lift_by, num_tcoeffs=derivatives + 1
    )

    cstate = constraint.init_linearization()
    fx, cstate = constraint.linearize(iwp.init, cstate, damp=0.0, t=residual.t0)

    _observed, reverted = fx.revert(iwp.init, solve_triu=linalg.lstsq_svd)

    updated = reverted.apply_flat(0.0)
    received = updated.mean
    if lift_by == "max":
        assert testing.allclose(received, true_tcoeffs)
    else:
        assert testing.allclose(received[: 2 + lift_by], true_tcoeffs[: 2 + lift_by])


@parametrize_constraint_factory
@testing.parametrize("wrong_lift_by", [-1, 4, 100])
def test_wrong_lift_by_raises_error(constraint_factory: Callable, wrong_lift_by: int):
    """Assert that an out-of-range lift-by index raises a ValueError."""
    residual = residual_problem_sir()

    # 5 Taylor coefficients + residual-orders of 2 (constraints depend on u and du).
    ssm = probdiffeq.state_space_model_dense()
    iwp = ssm.prior_wiener_integrated([residual.u0], diffuse_derivatives=4)
    constraint = constraint_factory(
        residual, ssm=ssm, lift_by=wrong_lift_by, num_tcoeffs=4 + 1
    )

    cstate = constraint.init_linearization()
    with testing.raises(ValueError, match="Received"):
        _ = constraint.linearize(iwp.init, cstate, damp=0.0, t=residual.t0)
