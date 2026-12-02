"""Leverage dynamic calibration.

The output scale controls how much the solver trusts its prior relative to the ODE.
The dynamic solver adapts this scale at every step, tracking the local magnitude
of the solution.
The MLE solver fits a single constant scale across all steps.

On an exponentially growing solution, the difference is clearly visible:
the dynamic solver's output scale grows with the solution,
so its posterior mean follows the exponential.
The MLE solver's mean drifts back to the origin
(much like fitting an exponential with a piecewise polynomial).
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from probdiffeq import ivpsolve, probdiffeq

# Fail this notebook on NaN detection (to catch those in the CI)
jax.config.update("jax_debug_nans", True)


def main(num_points=200):
    """Solve a linear ODE with dynamic vs MLE solvers."""

    @probdiffeq.ode
    def vf(y, /, *, t):
        """Evaluate the affine vector field."""
        del t
        return 2 * y

    t0, t1 = 0.0, 3.0
    u0 = jnp.asarray(1.0)
    ts = jnp.linspace(t0, t1, num=num_points, endpoint=True)

    tcoeffs = (u0, vf(u0, t=t0))
    ssm = probdiffeq.state_space_model_dense()
    iwp = ssm.prior_wiener_integrated(tcoeffs, output_scale=1.0)
    ts1 = ssm.constraint_ode_ts1(vf)
    strategy = probdiffeq.strategy_filter()

    solvers = {
        "Dynamic (time-varying scale)": probdiffeq.solver_dynamic(
            strategy=strategy, constraint=ts1
        ),
        "MLE (constant scale)": probdiffeq.solver_mle(
            strategy=strategy, constraint=ts1
        ),
    }

    fig, (axes_linear, axes_log) = plt.subplots(
        ncols=len(solvers), nrows=2, sharex=True, sharey="row"
    )
    columns = zip(solvers.items(), axes_linear, axes_log)
    for (title, solver), ax_linear, ax_log in columns:
        solve = ivpsolve.solve_fixed_grid(solver=solver)
        solve_jit = jax.jit(solve)
        solution = solve_jit(iwp, grid=ts)

        ax_linear.set_title(title, fontsize="medium")
        plot_solution_and_target(ax_linear, ts=ts, u=solution.u.mean[0])
        plot_solution_and_target(ax_log, ts=ts, u=solution.u.mean[0])
        ax_log.set_yscale("log")
        ax_log.set_xlabel("Time t", fontsize="medium")

    axes_linear[0].set_xlim((t0, t1))
    axes_linear[0].set_ylabel("Linear scale", fontsize="medium")
    axes_log[0].set_ylabel("Logarithmic scale", fontsize="medium")
    fig.align_ylabels()
    plt.show()


def plot_solution_and_target(ax, *, ts, u):
    """Plot a posterior mean next to the exact solution."""
    target = jnp.exp(2 * ts)
    ax.plot(ts, target, label="Target", color="black", linewidth=0.5, linestyle="--")
    ax.plot(ts, u, label="Posterior mean", color="C0", linewidth=1.5, alpha=0.75)
    ax.legend()


if __name__ == "__main__":
    main()
