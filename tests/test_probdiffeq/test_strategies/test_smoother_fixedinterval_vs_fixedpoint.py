"""The fixedpoint-smoother and smoother should yield identical results.

That is, when called with correct adaptive- and checkpoint-setups.
"""

from probdiffeq import ivpsolve, probdiffeq
from probdiffeq.backend import func, ode, testing
from probdiffeq.util import test_util


def lotka_volterra_with_tcoeffs():
    """Load the Lotka-Volterra IVP and compute its Taylor coefficients."""
    vf, (u0,), (t0, t1) = ode.ivp_lotka_volterra()
    vf = probdiffeq.ode(vf)
    jetexpand = probdiffeq.jetexpand_ode_padded_scan(num=2)
    tcoeffs, _ = jetexpand(vf, [u0], t=t0)
    return vf, tcoeffs, (t0, t1)


def solve_smoother_fixedinterval(ssm_factory):
    """Solve adaptively with the fixed interval smoother using save-every-step."""
    vf, tcoeffs, (t0, t1) = lotka_volterra_with_tcoeffs()
    ssm = ssm_factory()
    iwp = ssm.prior_wiener_integrated(tcoeffs)
    ts0 = ssm.constraint_ode_ts0(vf)
    strategy = probdiffeq.strategy_smoother_fixedinterval()
    solver = probdiffeq.solver(strategy=strategy, constraint=ts0)
    error = probdiffeq.error_residual_std(constraint=ts0)
    solve = test_util.solve_adaptive_save_every_step(error=error, solver=solver)
    return solve(iwp, t0=t0, t1=t1, dt0=0.1, atol=1e-3, rtol=1e-3)


@testing.parametrize(
    "ssm_factory",
    [
        probdiffeq.state_space_model_dense,
        probdiffeq.state_space_model_isotropic,
        probdiffeq.state_space_model_blockdiag,
    ],
)
def test_fixedpoint_smoother_equivalent_same_grid(ssm_factory) -> None:
    """Test that with save_at=smoother_solution.t, the results should be identical."""
    solution_smoother = solve_smoother_fixedinterval(ssm_factory)

    vf, tcoeffs, _ = lotka_volterra_with_tcoeffs()
    ssm = ssm_factory()
    iwp = ssm.prior_wiener_integrated(tcoeffs)
    ts0 = ssm.constraint_ode_ts0(vf)
    strategy = probdiffeq.strategy_smoother_fixedpoint()
    solver = probdiffeq.solver(strategy=strategy, constraint=ts0)
    error = probdiffeq.error_residual_std(constraint=ts0)

    save_at = solution_smoother.t
    solve = ivpsolve.solve_adaptive_save_at(error=error, solver=solver)
    solution_fixedpoint = func.jit(solve)(
        iwp, save_at=save_at, dt0=0.1, atol=1e-3, rtol=1e-3
    )

    sol_fp, sol_sm = solution_fixedpoint, solution_smoother  # alias for brevity
    assert testing.allclose(sol_fp.t, sol_sm.t)
    assert testing.allclose(sol_fp.u.mean, sol_sm.u.mean)
    assert testing.allclose(sol_fp.u.std, sol_sm.u.std)
    assert testing.allclose(sol_fp.u, sol_sm.u)
    assert testing.allclose(sol_fp.num_steps, sol_sm.num_steps)
    assert testing.allclose(
        sol_fp.solution_full.posterior.marginal, sol_sm.solution_full.posterior.marginal
    )

    # The backward conditionals use different parametrisations
    # but implement the same transitions
    cond_fp, cond_sm = (
        sol_fp.solution_full.posterior.conditional,
        sol_sm.solution_full.posterior.conditional,
    )
    cond_fp = func.vmap(lambda c: c.preconditioner_apply())(cond_fp)
    cond_sm = func.vmap(lambda c: c.preconditioner_apply())(cond_sm)
    assert testing.allclose(cond_fp, cond_sm)
