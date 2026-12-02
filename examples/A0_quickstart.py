"""Get started.

Set up the complete solver pipeline step by step:
define an ODE, expand Taylor coefficients, build a prior, a strategy, a constraint,
and an error estimator, then call the adaptive solver.
"""

import jax
import jax.numpy as jnp

from probdiffeq import ivpsolve, probdiffeq

# Fail this notebook on NaN detection (to catch those in the CI)
jax.config.update("jax_debug_nans", True)


def main():
    """Solve the logistic equation."""
    # Define a differential equation

    @probdiffeq.ode
    def vf(y, /, *, t):
        """Evaluate the dynamics of the logistic ODE."""
        del t  # unused argument
        return 2 * y * (1 - y)

    u0 = jnp.asarray(0.1)
    t0, t1 = 0.0, 5.0

    # Choose a state-space model factorisation
    ssm = probdiffeq.state_space_model_dense()

    # Initialize Taylor coefficients and construct the prior
    jetexpand = probdiffeq.jetexpand_ode_padded_scan(num=2)
    tcoeffs, _ = jetexpand(vf, (u0,), t=t0)
    prior = ssm.prior_wiener_integrated(tcoeffs)

    # Build the rest of the solver
    strategy = probdiffeq.strategy_filter()
    constraint = ssm.constraint_ode_ts1(vf)
    solver = probdiffeq.solver_mle(strategy=strategy, constraint=constraint)
    error = probdiffeq.error_residual_std(constraint=constraint)
    solve = ivpsolve.solve_adaptive_save_at(solver=solver, error=error)

    # Solve the ODE
    save_at = jnp.linspace(t0, t1, num=100, endpoint=True)
    solve_jit = jax.jit(solve)
    solution = solve_jit(prior, save_at, atol=1e-3, rtol=1e-3)

    # Compare the terminal value to the closed-form solution
    mean = solution.u.mean[0][-1]
    std = solution.u.std[0][-1]
    exact = 1 / (1 + (1 / u0 - 1) * jnp.exp(-2 * t1))
    print(f"Solution at t1: {mean:.5f} +/- {std:.1e} (exact: {exact:.5f})")


if __name__ == "__main__":
    main()
