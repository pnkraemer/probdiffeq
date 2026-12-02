"""Some solvers are more stable than others.

IWP and IOUP priors combined with TS0 or TS1 constraints differ widely in stability.
The IOUP prior and the TS1 constraint each improve stability, and their combination
requires an order of magnitude fewer steps than IWP with TS0.

Source: Bosch, Hennig, Tronarp (2023), "Probabilistic exponential integrators",
NeurIPS 36, 40450-40467.
"""

import functools

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from probdiffeq import ivpsolve, probdiffeq

# Fail this notebook on NaN detection (to catch those in the CI)
jax.config.update("jax_debug_nans", True)


def main():
    """Plot the solution of a linear ODE with different solvers and priors."""
    A = jnp.asarray([[-0.5, 20], [0, -20]])

    def linear_part(u):
        return A @ u

    @probdiffeq.ode
    def vf(u, *, t):
        """Evaluate a linear vector field."""
        del t
        return linear_part(u)

    u0 = jnp.asarray([0.0, 1.0])
    t0, t1 = 0.0, 3.0

    # Set up a state-space model over Taylor coefficients
    ssm = probdiffeq.state_space_model_dense()

    # Build a solver
    jetexpand = probdiffeq.jetexpand_ode_padded_scan(num=3)
    tcoeffs, _ = jetexpand(vf, (u0,), t=t0)
    iwp = ssm.prior_wiener_integrated(tcoeffs)
    strategy = probdiffeq.strategy_smoother_fixedinterval()
    ioup = ssm.prior_ornstein_uhlenbeck_integrated(linear_part, tcoeffs)
    ts0 = ssm.constraint_ode_ts0(vf)
    ts1 = ssm.constraint_ode_ts1(vf)

    # Prepare the plot
    fig, axes = plt.subplots(ncols=4, figsize=(13, 3), constrained_layout=True)
    # Each solver gets roughly the fewest steps that still yield a stable solution
    solvers = [
        ("IWP + TS0", iwp, ts0, 300),
        ("IOUP + TS0", ioup, ts0, 275),
        ("IWP + TS1", iwp, ts1, 15),
        ("IOUP + TS1", ioup, ts1, 6),
    ]
    for i, ((label, prior, constraint, num), ax) in enumerate(
        zip(solvers, axes.flatten())
    ):
        # Set up the solver and solve the ODE
        solver = probdiffeq.solver_mle(strategy=strategy, constraint=constraint)
        solve = ivpsolve.solve_fixed_grid(solver=solver)
        grid = jnp.linspace(t0, t1, num=num, endpoint=True)
        solve_jit = jax.jit(solve)
        solution = solve_jit(prior, grid=grid)

        # Calculate the solution at a finer grid for plotting
        ts = jnp.linspace(t0 + 1e-4, t1 - 1e-4, num=200, endpoint=True)
        dense = functools.partial(solver.offgrid_marginals, solution=solution)
        dense_jit = jax.jit(jax.vmap(dense))
        u = dense_jit(ts)

        # Plot the solution
        ax.set_title(f"{label} ({num} steps)", fontsize="medium")
        for d in (0, 1):
            ax.plot(
                solution.t,
                solution.u.mean[0][:, d],
                ".",
                alpha=0.75,
                markerfacecolor=f"C{i}",
                markeredgecolor="black",
            )
            m, s = u.mean[0][:, d], u.std[0][:, d]
            ax.plot(ts, m, alpha=0.5, color=f"C{i}")
            ax.fill_between(ts, m - s, m + s, alpha=0.25, color=f"C{i}")

        # Set axis limits and labels
        ax.set_xlim((t0 - 0.05, t1 + 0.05))
        ax.set_ylim((-0.125, 1.125))
        ax.set_xlabel("Time", fontsize="medium")

    axes[0].set_ylabel("State", fontsize="medium")
    fig.align_ylabels()
    plt.show()


if __name__ == "__main__":
    main()
