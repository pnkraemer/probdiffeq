"""Taylor coefficients as central data structures.

Taylor coefficients are passed through the entire solver pipeline.
Any sequence type works: lists, tuples, and named tuples all behave identically.
Statistical outputs inherit the same container structure as the initial coefficients:
means, standard deviations, and posterior samples all match the type
and field names of the Taylor coefficient container.
"""

import collections

import jax
import jax.numpy as jnp

from probdiffeq import ivpsolve, probdiffeq

# Fail this notebook on NaN detection (to catch those in the CI)
jax.config.update("jax_debug_nans", True)


def main():
    """Explore different Taylor coefficients."""
    # We start by defining an ODE.

    @probdiffeq.ode
    def vf(y, /, *, t):
        """Evaluate the dynamics of the logistic ODE."""
        del t  # unused argument
        return 2 * y * (1 - y)

    u0 = jnp.asarray(0.1)
    t0, t1 = 0.0, 5.0
    solve_jit = jax.jit(solve, static_argnums=[0])

    # Solve with a list of Taylor coefficients.
    # The posterior mean and standard deviation are lists, too.

    jetexpand = probdiffeq.jetexpand_ode_padded_scan(num=2)
    tcoeffs_list, _ = jetexpand(vf, (u0,), t=t0)
    solution = solve_jit(vf, tcoeffs_list, t0=t0, t1=t1)

    print()
    print("Taylor coefficients (list):", jax.tree.map(jnp.shape, tcoeffs_list))
    print("Posterior mean:", jax.tree.map(jnp.shape, solution.u.mean))
    print("Posterior std:", jax.tree.map(jnp.shape, solution.u.std))

    # Anything that behaves like a list works.
    # For example, we can use lists or tuples, but also named tuples.

    CustomTCoeffs = collections.namedtuple(
        "CustomTCoeffs", ["state", "velocity", "acceleration"]
    )
    tcoeffs = CustomTCoeffs(*tcoeffs_list)
    solution = solve_jit(vf, tcoeffs, t0=t0, t1=t1)

    print()
    print("Taylor coefficients (named tuple):", jax.tree.map(jnp.shape, tcoeffs))
    print("Posterior mean:", jax.tree.map(jnp.shape, solution.u.mean))
    print("Posterior std:", jax.tree.map(jnp.shape, solution.u.std))
    assert isinstance(solution.u.mean, CustomTCoeffs)
    assert isinstance(solution.u.std, CustomTCoeffs)

    # Posterior samples inherit the same structure.

    key = jax.random.PRNGKey(seed=15)
    posterior = solution.solution_full.posterior
    sample_one = posterior.sample(key)
    sample_many = posterior.sample(key, shape=(1, 2, 3))

    print()
    print("One sample:", jax.tree.map(jnp.shape, sample_one))
    print("Many samples:", jax.tree.map(jnp.shape, sample_many))
    assert isinstance(sample_one, CustomTCoeffs)
    assert isinstance(sample_many, CustomTCoeffs)


def solve(vf, tc, *, t0, t1):
    """Solve the ODE."""
    ssm = probdiffeq.state_space_model_dense()
    prior = ssm.prior_wiener_integrated(tc)
    ts0 = ssm.constraint_ode_ts0(vf)
    strategy = probdiffeq.strategy_smoother_fixedpoint()
    solver = probdiffeq.solver_mle(strategy=strategy, constraint=ts0)
    ts = jnp.linspace(t0, t1, endpoint=True, num=10)
    error = probdiffeq.error_residual_std(constraint=ts0)
    solve_fn = ivpsolve.solve_adaptive_save_at(solver=solver, error=error)
    return solve_fn(prior, save_at=ts, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    main()
