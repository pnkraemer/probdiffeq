"""Simulate DAEs.

Solve a differential-algebraic equation, namely, the Robertson problem.
The Robertson problem is interesting for two reasons.
It has an exponential timescale, so adaptive steps are essential.
Its solution components live on vastly different scales,
so a good prior model is important.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from probdiffeq import ivpsolve, probdiffeq

# Fail this notebook on NaN detection (to catch those in the CI)
jax.config.update("jax_debug_nans", True)

# Double precision because adaptive steps with stiff DAEs
jax.config.update("jax_enable_x64", True)


def main(t0=1e-6, t1=1e5) -> None:
    """Solve the Robertson DAE and plot the solution and its uncertainty."""

    @probdiffeq.residual_velocity
    def differential(u, du, /, *, t):
        del t
        return du[:2] - dynamics(u)

    def dynamics(y):
        k1, k2, k3 = 0.04, 3e7, 1e4
        f0 = -k1 * y[0] + k3 * y[1] * y[2]
        f1 = k1 * y[0] - k2 * y[1] ** 2 - k3 * y[1] * y[2]
        return jnp.stack([f0, f1])

    @probdiffeq.residual_position
    def algebraic(u, *, t):
        del t
        return u[0] + u[1] + u[2] - 1

    ssm = probdiffeq.state_space_model_dense()

    jetexpand = probdiffeq.jetexpand_residual(num=4)
    residual = probdiffeq.residual_from_stack(differential, algebraic)
    tcoeffs, _ = jetexpand(residual, [jnp.array([1.0, 0.0, 0.0])], t=t0)

    # This base scale is critical to Robertson, because
    # the solutions live on vastly different scales
    # (but don't vary much within these scales).
    base_scale = jnp.asarray([0.8, 2e-05, 0.2])
    iwp = ssm.prior_wiener_integrated(tcoeffs, output_scale=base_scale)

    # Linearise the residual at the maximum-a-posteriori Taylor point,
    # which iterates to convergence. Stiff DAEs need this iteration.
    taylor_point = probdiffeq.taylor_point_maximum_a_posteriori()
    jet = ssm.constraint_residual(residual, taylor_point=taylor_point)
    strategy = probdiffeq.strategy_smoother_fixedpoint()
    solver = probdiffeq.solver_dynamic(strategy=strategy, constraint=jet)

    # The state-error-estimate doesn't care about the dimension
    # of the DAE, which is exactly what we need here
    error = probdiffeq.error_state_std(constraint=jet)

    # Linear spacing on a log-scale
    save_at = 2.0 ** jnp.linspace(jnp.log2(t0), jnp.log2(t1), num=200)
    solve = ivpsolve.solve_adaptive_save_at(solver=solver, error=error)
    solve_jit = jax.jit(solve)
    solution = solve_jit(iwp, save_at=save_at, atol=1e-9, rtol=1e-7)

    fig, ax = plt.subplots(ncols=2, nrows=3, figsize=(5, 5), sharex=True)
    ax[0][0].set_title("Robertson solution", fontsize="medium")
    ax[0][1].set_title("Standard deviations", fontsize="medium")
    for k, (ax_mean, ax_std) in enumerate(ax):
        ax_mean.semilogx(save_at, solution.u.mean[0][:, k])
        ax_std.loglog(save_at, solution.u.std[0][:, k])
        ax_mean.set_ylabel(f"State $y_{k + 1}$", fontsize="medium")

    ax[2][0].set_xlabel("Time $t$", fontsize="medium")
    ax[2][1].set_xlabel("Time $t$", fontsize="medium")
    ax[0][0].set_xlim((t0, t1))

    plt.tight_layout()
    fig.align_ylabels()
    plt.show()


if __name__ == "__main__":
    main()
