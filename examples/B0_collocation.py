"""Understand the ODE posterior.

Diffuse initialisation of the prior yields samples that do not satisfy the ODE.
Taylor-coefficient initialisation yields samples that approximately satisfy it.
Conditioning on the ODE (forming the posterior) collapses residuals near zero.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from probdiffeq import ivpsolve, probdiffeq

# Fail this notebook on NaN detection (to catch those in the CI)
jax.config.update("jax_debug_nans", True)


def main(num_samples=20, num_points=500, seed=1):
    """Sample from a probabilistic solution and plot residuals."""
    # Create an ODE problem.

    @probdiffeq.ode
    def vector_field(y, /, *, t):
        """Evaluate the logistic ODE vector field."""
        del t
        return 10.0 * y * (2.0 - y)

    t0, t1 = 0.0, 2.5
    u0 = jnp.asarray(0.1)
    ts = jnp.linspace(t0, t1, num=num_points, endpoint=True)
    ssm = probdiffeq.state_space_model_dense()

    # "Bad" prior (no Taylor coefficients)
    iwp_diffuse = ssm.prior_wiener_integrated(
        [u0], diffuse_derivatives=2, output_scale=10.0
    )
    mseq_diffuse = probdiffeq.MarkovSequence.from_grid(
        iwp_diffuse, grid=ts, reverse=False
    )

    # "Good" prior (Taylor coefficients)
    jetexpand = probdiffeq.jetexpand_ode_padded_scan(num=2)
    tcoeffs, _ = jetexpand(vector_field, (u0,), t=t0)
    iwp = ssm.prior_wiener_integrated(tcoeffs, output_scale=10.0)
    mseq_tcoeffs = probdiffeq.MarkovSequence.from_grid(iwp, grid=ts, reverse=False)

    # Posterior
    ts1 = ssm.constraint_ode_ts1(vector_field)
    strategy = probdiffeq.strategy_smoother_fixedpoint()
    solver = probdiffeq.solver(strategy=strategy, constraint=ts1)
    error = probdiffeq.error_residual_std(constraint=ts1)
    solve = ivpsolve.solve_adaptive_save_at(solver=solver, error=error)
    solve_jit = jax.jit(solve)
    sol = solve_jit(iwp, save_at=ts, atol=1e-1, rtol=1e-1)
    mseq_posterior = sol.solution_full.posterior

    # Sample from all three distributions.
    key = jax.random.PRNGKey(seed=seed)
    sample_shape = (num_samples,)
    samples = {
        "IWP w/ diffuse initialisation": mseq_diffuse.sample(key, shape=sample_shape),
        "IWP w/ Taylor coefficients": mseq_tcoeffs.sample(key, shape=sample_shape),
        "Posterior": mseq_posterior.sample(key, shape=sample_shape),
    }
    plot_samples_and_residuals(samples, ts=ts, vector_field=vector_field)


def plot_samples_and_residuals(samples: dict, *, ts, vector_field):
    """Plot samples, their ODE residuals, and the log-residuals."""
    fig, (axes_state, axes_residual, axes_log_abs) = plt.subplots(
        nrows=3,
        ncols=len(samples),
        sharex=True,
        sharey="row",
        constrained_layout=True,
        figsize=(8, 5),
    )

    sample_style = {"marker": "None", "alpha": 0.99, "linewidth": 0.75}
    columns = zip(samples.items(), axes_state, axes_residual, axes_log_abs)
    for i, ((title, x), ax_state, ax_residual, ax_log_abs) in enumerate(columns):
        res = residual(x, ts=ts, vector_field=vector_field)
        ax_state.set_title(title, fontsize="medium")
        ax_state.plot(ts, x[0].T, **sample_style, color=f"C{i}")
        ax_residual.plot(ts, res.T, **sample_style, color=f"C{i}")
        ax_log_abs.plot(ts, jnp.log10(jnp.abs(res)).T, **sample_style, color=f"C{i}")
        ax_log_abs.set_xlabel("Time $t$", fontsize="medium")

    t0, t1 = ts[0], ts[-1]
    axes_state[0].set_xticks((t0, (t0 + t1) / 2, t1))
    axes_state[0].set_xlim((t0, t1))
    axes_state[0].set_ylim((-1, 3))
    axes_state[0].set_yticks((-1, 1, 3))
    axes_residual[0].set_ylim((-10.0, 20))
    axes_residual[0].set_yticks((-10.0, 5, 20))
    axes_log_abs[0].set_ylim((-6, 4))
    axes_log_abs[0].set_yticks((-6, -1, 4))

    axes_state[0].set_ylabel("Solution", fontsize="medium")
    axes_residual[0].set_ylabel("Residual", fontsize="medium")
    axes_log_abs[0].set_ylabel("Log-residual", fontsize="medium")
    fig.align_ylabels()
    plt.show()


def residual(x, *, ts, vector_field):
    """Evaluate the ODE residual of samples of (state, derivative) trajectories."""

    def residual_single(u, du, t):
        return du - vector_field(u, t=t)

    residual_trajectory = jax.vmap(residual_single)
    residual_samples = jax.vmap(residual_trajectory, in_axes=(0, 0, None))
    return residual_samples(x[0], x[1], ts)


if __name__ == "__main__":
    main()
