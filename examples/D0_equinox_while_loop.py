"""Enable reverse-mode derivatives.

Reverse-mode differentiation through a `jax.lax.while_loop` is not supported,
because it would need to store every iteration,
and the number of iterations is not known in advance.
Equinox provides a bounded while loop that runs at most a fixed number of steps
(and uses checkpointing to keep memory small),
which makes reverse-mode differentiation possible.
This example shows how switching to `equinox.internal.while_loop` enables
reverse-mode differentiation of adaptive IVP solvers.
"""

import equinox
import jax
import jax.numpy as jnp

from probdiffeq import ivpsolve, probdiffeq

# Fail this notebook on NaN detection (to catch those in the CI)
jax.config.update("jax_debug_nans", True)


def main(max_steps=100):
    """Differentiate an adaptive solver with and without a bounded while loop."""
    u0 = jnp.asarray([0.1])

    # This is the default behaviour:
    simulate = simulator(while_loop=jax.lax.while_loop)
    value_and_grad = jax.jit(jax.value_and_grad(simulate))
    try:
        value_and_grad(u0)
    except ValueError as err:
        print(f"Caught error:\n\t {err}")

    # This while-loop makes the solver differentiable:
    def while_loop_bounded(*a, **kw):
        """Evaluate a bounded while loop."""
        return equinox.internal.while_loop(
            *a, **kw, kind="bounded", max_steps=max_steps
        )

    simulate = simulator(while_loop=while_loop_bounded)
    value_and_grad = jax.jit(jax.value_and_grad(simulate))
    value, gradient = value_and_grad(u0)
    print(f"Value: {value}")
    print(f"Gradient with respect to the initial value: {gradient}")


def simulator(while_loop):
    """Construct a function that maps an initial value to a scalar summary."""

    @probdiffeq.ode
    def vf(y, /, *, t):  # noqa: ARG001
        """Evaluate the vector field."""
        return 0.5 * y * (1 - y)

    t0, t1 = 0.0, 1.0
    jetexpand = probdiffeq.jetexpand_ode_padded_scan(num=1)
    ssm = probdiffeq.state_space_model_isotropic()
    ts0 = ssm.constraint_ode_ts0(vf)
    strategy = probdiffeq.strategy_smoother_fixedpoint()
    solver = probdiffeq.solver(strategy=strategy, constraint=ts0)
    error = probdiffeq.error_residual_std(constraint=ts0)
    solve_adaptive = ivpsolve.solve_adaptive_terminal_values(
        solver=solver, error=error, while_loop=while_loop
    )

    def simulate(u0):
        """Evaluate the initial-value-to-solution function."""
        tcoeffs, _ = jetexpand(vf, (u0,), t=t0)
        iwp = ssm.prior_wiener_integrated(tcoeffs)
        sol = solve_adaptive(iwp, t0=t0, t1=t1, atol=1e-3, rtol=1e-3)

        # Any scalar function of the IVP solution would do
        # Try the log-marginal-likelihood losses (see the other tutorials).
        return jnp.dot(sol.u.mean[0], sol.u.mean[0])

    return simulate


if __name__ == "__main__":
    main()
