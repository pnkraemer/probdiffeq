"""Customise the constraints.

The default ODE constraint checks whether the numerical solution satisfies the ODE.
A custom residual constraint can enforce any additional structure on top,
for example conservation of a physical invariant such as the Hamiltonian energy.
The custom residual solver preserves the invariant more accurately
than the standard solver.

Source: Bosch, Tronarp, Hennig (2022). Pick and mix information operators
for probabilistic ODE solvers. AISTATS 2022.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from probdiffeq import ivpsolve, probdiffeq

# Fail this notebook on NaN detection (to catch those in the CI)
jax.config.update("jax_debug_nans", True)


def main(num_points=500, atol=1e-2, rtol=1e-2):
    """Enforce the probabilistic solver to preserve Hamiltonians."""
    # Solve at relatively poor tolerances to make the Hamiltonian drift more obvious.
    t0, t1 = 0.0, 100.0
    save_at = jnp.linspace(t0, t1, endpoint=True, num=num_points)
    u0_1st = jnp.array([1.0, 0.0, 0.0, 1.0])

    # A good solution conserves the Hamiltonian.
    H0 = hamiltonian_1st(u0_1st)

    ssm = probdiffeq.state_space_model_dense()
    strategy = probdiffeq.strategy_smoother_fixedpoint()

    # Standard solver: the first-order ODE constraint
    iwp = ssm.prior_wiener_integrated([u0_1st], diffuse_derivatives=2)
    ts1 = ssm.constraint_ode_ts1(vf_1st)
    solver = probdiffeq.solver_mle(strategy=strategy, constraint=ts1)
    error = probdiffeq.error_state_std(constraint=ts1)
    solve = ivpsolve.solve_adaptive_save_at(solver=solver, error=error)
    solve_jit = jax.jit(solve)
    sol_standard = solve_jit(iwp, save_at=save_at, atol=atol, rtol=rtol)
    u_standard = jnp.split(sol_standard.u.mean[0], 2, axis=-1)

    # The harmonic oscillator calls for a custom constraint because
    # we know: (i) the ODE is second order; (ii) the Hamiltonian should be conserved.
    # We don't use high orders because high-order initialisation
    # of custom-constraint solvers is an open problem.
    # But for low-order solvers, custom residuals work well.
    u0, du0 = jnp.split(u0_1st, 2)
    iwp = ssm.prior_wiener_integrated([u0, du0], diffuse_derivatives=1)
    residual_constraint = ssm.constraint_residual(residual)
    solver = probdiffeq.solver_mle(strategy=strategy, constraint=residual_constraint)

    # The state-based error estimate works for any residual structure
    error = probdiffeq.error_state_std(constraint=residual_constraint)
    solve = ivpsolve.solve_adaptive_save_at(solver=solver, error=error)
    solve_jit = jax.jit(solve)
    sol_custom = solve_jit(iwp, save_at=save_at, atol=atol, rtol=rtol)
    u_custom = sol_custom.u.mean[:2]

    # Plot both solutions.
    # See how much better the custom residual solver preserves the Hamiltonian?
    solutions = {"Standard solver": u_standard, "Custom residual": u_custom}
    fig, ax = plt.subplots(ncols=2, figsize=(8, 3), constrained_layout=True)
    eps = jnp.sqrt(jnp.finfo(save_at.dtype).eps)
    for label, (u, du) in solutions.items():
        hamiltonian = jax.vmap(hamiltonian_2nd)(u, du)
        ax[0].plot(u[:, 0], u[:, 1], "-", label=label)
        ax[1].semilogy(save_at, eps + jnp.abs(hamiltonian - H0), label=label)

    ax[0].set_title("Differential equation solution", fontsize="medium")
    ax[0].set_xlabel("$x_1$")
    ax[0].set_ylabel("$x_2$")
    ax[0].legend()
    ax[1].set_title("Hamiltonian error", fontsize="medium")
    ax[1].set_xlabel("Time $t$")
    ax[1].set_ylabel("Error")
    ax[1].legend()
    fig.align_ylabels()
    plt.show()


@probdiffeq.ode
def vf_1st(y, /, *, t):
    """Evaluate the harmonic oscillator dynamics."""
    u, du = jnp.split(y, 2)
    return jnp.concatenate([du, vf_2nd(u, du, t=t)])


def hamiltonian_1st(y):
    """Evaluate the Hamiltonian of the harmonic oscillator."""
    u, du = jnp.split(y, 2)
    return hamiltonian_2nd(u, du)


def hamiltonian_2nd(u, du):
    """Evaluate the Hamiltonian of the harmonic oscillator."""
    kinetic = 0.5 * jnp.dot(du, du)
    potential = 0.5 * jnp.dot(u, u)
    return kinetic + potential


@probdiffeq.residual_acceleration
def residual(u, du, ddu, /, *, t):
    """Evaluate a custom residual for the harmonic oscillator."""
    deriv = ddu - vf_2nd(u, du, t=t)
    hamil = hamiltonian_2nd(u, du) - 1.0  # the initial Hamiltonian
    return [deriv, hamil]  # any PyTree goes


def vf_2nd(y, dy, *, t):  # noqa: ARG001
    """Evaluate the harmonic oscillator as a 2nd-order problem."""
    return -y


if __name__ == "__main__":
    main()
