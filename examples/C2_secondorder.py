"""Solve second order IVPs without transformation.

Solve the restricted three-body problem first as a first-order IVP
(by concatenating position and velocity into a flat state vector),
then as its natural second-order IVP.
Both versions track the same number of Taylor coefficients,
but the second-order coefficients are half as large.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from probdiffeq import ivpsolve, probdiffeq

# Fail this notebook on NaN detection (to catch those in the CI)
jax.config.update("jax_debug_nans", True)


def main(num_points=250, atol=1e-5, rtol=1e-5):
    """Solve the three-body problem with and without transforming the problem."""
    # Restricted three-body problem (Arenstorf orbit).
    # Source: Hairer, Norsett, Wanner (1993), p. 129.
    mu = 0.012277471
    mp = 1.0 - mu
    u0 = jnp.asarray([0.994, 0.0])
    du0 = jnp.asarray([0.0, -2.00158510637908252240537862224])
    t0, t1 = 0.0, 17.0652165601579625588917206249

    def acceleration(y, dy):
        D1 = jnp.linalg.norm(jnp.asarray([y[0] + mu, y[1]])) ** 3.0
        D2 = jnp.linalg.norm(jnp.asarray([y[0] - mp, y[1]])) ** 3.0
        ddy0 = y[0] + 2 * dy[1] - mp * (y[0] + mu) / D1 - mu * (y[0] - mp) / D2
        ddy1 = y[1] - 2 * dy[0] - mp * y[1] / D1 - mu * y[1] / D2
        return jnp.asarray([ddy0, ddy1])

    @probdiffeq.ode
    def vf_1st(y, /, *, t):
        """Evaluate the three-body problem as a first-order IVP."""
        del t
        pos, vel = y[:2], y[2:]
        return jnp.concatenate([vel, acceleration(pos, vel)])

    @probdiffeq.ode_order_two
    def vf_2nd(y, dy, /, *, t):
        """Evaluate the three-body problem as a second-order IVP."""
        del t
        return acceleration(y, dy)

    # The second-order problem starts from (u0, du0), so it needs
    # one derivative fewer to track the same number of Taylor coefficients.
    save_at = jnp.linspace(t0, t1, endpoint=True, num=num_points)
    solve_kwargs = {"t0": t0, "save_at": save_at, "atol": atol, "rtol": rtol}
    u0_1st = (jnp.concatenate([u0, du0]),)
    solution_1st = solve_adaptive(vf_1st, u0_1st, num_derivatives=4, **solve_kwargs)
    solution_2nd = solve_adaptive(vf_2nd, (u0, du0), num_derivatives=3, **solve_kwargs)

    solutions = {"First-order IVP": solution_1st, "Second-order IVP": solution_2nd}
    _fig, axes = plt.subplots(ncols=2, figsize=(8, 3), sharey=True, tight_layout=True)
    for (title, solution), ax in zip(solutions.items(), axes):
        tcoeff_shapes = [m.shape[1:] for m in solution.u.mean]
        print(f"{title}: Taylor coefficient shapes {tcoeff_shapes}")

        u = solution.u.mean[0]
        ax.plot(u[:, 0], u[:, 1], marker=".")
        ax.set_title(title, fontsize="medium")
        ax.set_xlabel("Position $y_1$", fontsize="medium")

    axes[0].set_ylabel("Position $y_2$", fontsize="medium")
    plt.show()


def solve_adaptive(vf, initial_values, *, num_derivatives, t0, save_at, atol, rtol):
    """Solve an IVP with an isotropic, MLE-calibrated filter."""
    jetexpand = probdiffeq.jetexpand_ode_padded_scan(num=num_derivatives)
    tcoeffs, _ = jetexpand(vf, initial_values, t=t0)
    ssm = probdiffeq.state_space_model_isotropic()
    iwp = ssm.prior_wiener_integrated(tcoeffs, output_scale=1.0)
    ts0 = ssm.constraint_ode_ts0(vf)
    strategy = probdiffeq.strategy_filter()
    solver = probdiffeq.solver_mle(strategy=strategy, constraint=ts0)
    error = probdiffeq.error_residual_std(constraint=ts0)
    solve = ivpsolve.solve_adaptive_save_at(solver=solver, error=error)
    solve_jit = jax.jit(solve)
    return solve_jit(iwp, save_at=save_at, atol=atol, rtol=rtol)


if __name__ == "__main__":
    main()
