"""Assert that the base adaptive solver is accurate."""

from probdiffeq import ivpsolve, probdiffeq
from probdiffeq.backend import func, np, ode, structs, testing, tree
from probdiffeq.backend.typing import Callable


def _prior_wiener_integrated(ssm, tcoeffs, **kw):
    return ssm.prior_wiener_integrated(tcoeffs, **kw)


def _constraint_ts0(ssm, ode):
    return ssm.constraint_ode_ts0(ode)


@structs.dataclass
class Factory:
    """A solver factory.

    This data structure ensures that we don't test
    the product space of all configurations, whose size
    would grow too quickly.

    Instead, we carry defaults for each parameter
    and make each case only vary one of the parameters.
    """

    prior: Callable = _prior_wiener_integrated
    strategy: Callable = probdiffeq.strategy_filter
    solver: Callable = probdiffeq.solver
    jacobian: probdiffeq.Jacobian = probdiffeq.jacobian_materialize()

    # ts1 default because it uses more backend functions (eg Jacobians)
    # so the tests gain relevance
    constraint: Callable = _constraint_ts0
    error: Callable = probdiffeq.error_residual_std


def factory_prior_wiener_integrated():
    """Use the integrated Wiener process prior."""

    def prior(ssm, tcoeffs, **kw):
        return ssm.prior_wiener_integrated(tcoeffs, **kw)

    return Factory(prior=prior)


def factory_prior_ioup():
    """Use the integrated Ornstein-Uhlenbeck process prior."""

    def prior(ssm, tcoeffs, **kwargs):
        try:

            def linop(u, /):
                return tree.tree_map(lambda s: 0.01 * np.flip(s), u)

            return ssm.prior_ornstein_uhlenbeck_integrated(linop, tcoeffs, **kwargs)
        except NotImplementedError:
            reason = "This prior is not implemented"
            reason += ", likely due to the selected state-space factorisation."
            testing.skip(reason)

    return Factory(prior=prior)


def factory_strategy_filter():
    """Use the filter strategy."""
    return Factory(strategy=probdiffeq.strategy_filter)


def factory_strategy_smoother_fixedpoint():
    """Use the fixed point smoother strategy."""
    return Factory(strategy=probdiffeq.strategy_smoother_fixedpoint)


def factory_solver_solver():
    """Use the base solver."""
    return Factory(solver=probdiffeq.solver)


def factory_solver_mle():
    """Use the MLE solver."""
    return Factory(solver=probdiffeq.solver_mle)


def factory_solver_dynamic_without_relinearization():
    """Use the dynamic solver without relinearization after calibration."""
    dynamic = func.partial(
        probdiffeq.solver_dynamic, re_linearize_after_calibration=False
    )
    return Factory(solver=dynamic)


def factory_solver_dynamic_with_relinearization():
    """Use the dynamic solver with relinearization after calibration."""
    dynamic = func.partial(
        probdiffeq.solver_dynamic, re_linearize_after_calibration=True
    )
    return Factory(solver=dynamic)


def factory_constraint_ode_ts0():
    """Use the TS0 ODE constraint."""
    return Factory(constraint=lambda ssm, ode: ssm.constraint_ode_ts0(ode))


def factory_constraint_ode_ts1():
    """Use the TS1 ODE constraint."""
    return Factory(constraint=lambda ssm, ode: ssm.constraint_ode_ts1(ode))


def factory_jacobian_materialize_jacfwd():
    """Use a materialized Jacobian in forward mode."""
    return Factory(jacobian=probdiffeq.jacobian_materialize(jacfun=func.jacfwd))


def factory_jacobian_materialize_jacrev():
    """Use a materialized Jacobian in reverse mode."""
    return Factory(jacobian=probdiffeq.jacobian_materialize(jacfun=func.jacrev))


def factory_jacobian_monte_carlo_fwd():
    """Use a Monte Carlo Jacobian in forward mode."""
    return Factory(jacobian=probdiffeq.jacobian_monte_carlo_fwd())


def factory_jacobian_monte_carlo_rev():
    """Use a Monte Carlo Jacobian in reverse mode."""
    return Factory(jacobian=probdiffeq.jacobian_monte_carlo_rev())


def factory_constraint_residual_ts1():
    """Use a residual based constraint in place of TS1."""
    vf, _u0, (_t0, _t1) = ode.ivp_lotka_volterra()
    vf = probdiffeq.ode(vf)

    # Always materialize to stabilise blockdiagonal/isotropic TS1
    jacobian = probdiffeq.jacobian_materialize()

    @func.partial(probdiffeq.residual_velocity, jacobian=jacobian)
    def residual(u, du, /, *, t):
        vfu = vf.vector_field(jet_coords=(u,), t=t)
        return tree.tree_map(lambda a, b: a - b, [du], vfu)

    def constraint_fn(ssm, vf):
        try:
            del vf  # no vector fields, we use the residual instead
            return ssm.constraint_residual(residual)
        except NotImplementedError:
            reason = "This linearisation is not implemented"
            reason += ", likely due to the selected state-space factorisation."
            testing.skip(reason)

    return Factory(constraint=constraint_fn)


def factory_error_state_std_cached():
    """Use state-std error with relinearization before the error step."""
    error = func.partial(probdiffeq.error_state_std, re_linearize_before_error=True)
    return Factory(error=error)


def factory_error_state_std_not_cached():
    """Use state-std error without relinearization before the error step."""
    error = func.partial(probdiffeq.error_state_std, re_linearize_before_error=False)
    return Factory(error=error)


def factory_error_residual_std_cached():
    """Use residual-std error with relinearization before the error step."""
    error = func.partial(probdiffeq.error_residual_std, re_linearize_before_error=True)
    return Factory(error=error)


def factory_error_residual_std_not_cached():
    """Use residual-std error without relinearization before the error step."""
    error = func.partial(probdiffeq.error_residual_std, re_linearize_before_error=False)
    return Factory(error=error)


@testing.parametrize(
    "ssm_factory",
    [
        probdiffeq.state_space_model_dense,
        probdiffeq.state_space_model_isotropic,
        probdiffeq.state_space_model_blockdiag,
    ],
)
@testing.parametrize(
    "factory_fn",
    [
        factory_prior_wiener_integrated,
        factory_prior_ioup,
        factory_strategy_filter,
        factory_strategy_smoother_fixedpoint,
        factory_solver_solver,
        factory_solver_mle,
        factory_solver_dynamic_without_relinearization,
        factory_solver_dynamic_with_relinearization,
        factory_constraint_ode_ts0,
        factory_constraint_ode_ts1,
        factory_jacobian_materialize_jacfwd,
        factory_jacobian_materialize_jacrev,
        factory_jacobian_monte_carlo_fwd,
        factory_jacobian_monte_carlo_rev,
        factory_constraint_residual_ts1,
        factory_error_state_std_cached,
        factory_error_state_std_not_cached,
        factory_error_residual_std_cached,
        factory_error_residual_std_not_cached,
    ],
)
def test_output_matches_reference(ssm_factory, factory_fn: Callable) -> None:
    """Assert that the adaptive save-at solver closely matches a high-accuracy reference solution."""
    factory = factory_fn()
    vf, u0, (t0, t1) = ode.ivp_lotka_volterra()

    vf = probdiffeq.ode(vf, jacobian=factory.jacobian)
    ssm = ssm_factory()

    # Build a solver
    jetexpand = probdiffeq.jetexpand_ode_padded_scan(num=4)

    tcoeffs, _ = jetexpand(vf, u0, t=t0)
    prior = factory.prior(ssm, tcoeffs)
    strategy = factory.strategy()
    constraint = factory.constraint(ssm, vf)
    solver = factory.solver(strategy=strategy, constraint=constraint)
    # not all constraints have shape (d,):
    error_norm = probdiffeq.error_norm_rms_then_scale()
    error = factory.error(constraint=constraint, error_norm=error_norm)

    # Compute the PN solution
    save_at = np.linspace(t0, t1, endpoint=True, num=7)
    solve = ivpsolve.solve_adaptive_save_at(solver=solver, error=error)
    received = func.jit(solve)(prior, save_at=save_at, atol=1e-4, rtol=1e-4)

    # Compute a reference solution
    expected = ode.odeint_and_save_at(vf, u0, save_at=save_at, atol=1e-7, rtol=1e-7)

    # The results should be very similar
    assert testing.allclose(received.u.mean[0], expected)

    # Assert u and u_std have matching treedefs (that was wrong before)
    # but the shapes of the leaves may be different, e.g. STDs in isotropic
    # models are always scalar
    _, meandef = tree.tree_flatten_depth_one(received.u.mean)
    _, stddef = tree.tree_flatten_depth_one(received.u.std)
    match = tree.tree_map(lambda a, b: a == b, meandef, stddef)
    assert tree.tree_all(match)
