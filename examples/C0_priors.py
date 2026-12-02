"""Choose between prior distributions.

Every probabilistic ODE solver is built on a Gauss Markov prior.
Four prior types are compared here side by side:
the integrated Wiener process (IWP), the integrated Ornstein-Uhlenbeck process (IOUP),
a Matern 5/2 prior, and an oscillating prior.
Each encodes a different assumption about the smoothness of the ODE solution.
"""

import functools

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from probdiffeq import probdiffeq

# Fail this notebook on NaN detection (to catch those in the CI)
jax.config.update("jax_debug_nans", True)


def main(num_points=100, num_samples=3, t1=5.0):
    """Sample from various prior distributions."""
    ts = jnp.linspace(0.0, t1, num=num_points, endpoint=True)

    # Each prior is the solution of a linear ODE in the Taylor coefficients.
    ode_from_tcoeffs = functools.partial(
        probdiffeq.ode_autonomous_order_arbitrary, num_tcoeffs_in_args=3
    )

    @ode_from_tcoeffs
    def vf_oscillator(_u, du, _ddu, /):
        """Oscillating prior."""
        return -5 * du  # always the second highest coefficient

    @ode_from_tcoeffs
    def vf_matern(u, du, ddu, /):
        """Matern 5/2 prior."""
        ell = 0.5
        return -(ell**3) * u - 3 * ell**2 * du - 3 * ell * ddu

    @ode_from_tcoeffs
    def vf_ioup(_u, _du, ddu, /):
        """IOUP prior."""
        return -5 * ddu  # always the highest coefficient

    @ode_from_tcoeffs
    def vf_iwp(u, _du, _ddu, /):
        """IWP prior."""
        return 0.0 * u  # always zeros

    priors = {
        "Oscillating": vf_oscillator,
        "Matern 5/2": vf_matern,
        "IOUP": vf_ioup,
        "IWP": vf_iwp,
    }

    # Match the initial distribution to the stationary distribution of Matern
    ssm = probdiffeq.state_space_model_dense()
    tcoeffs_mean = [0.0, 0.0, 0.0]
    tcoeffs_std = [2.5, 0.7, 0.6]

    _fig, axes = plt.subplots(
        nrows=3, ncols=len(priors), sharex=True, figsize=(8, 5), constrained_layout=True
    )
    for i, ((title, vf_prior), ax_col) in enumerate(zip(priors.items(), axes.T)):
        sample = sample_prior(
            vf_prior,
            ssm=ssm,
            tcoeffs_mean=tcoeffs_mean,
            tcoeffs_std=tcoeffs_std,
            grid=ts,
            num_samples=num_samples,
        )
        key = jax.random.PRNGKey(i)
        samples, marginals = sample(key)

        # Plot samples and marginals
        ax_col[0].set_title(title, fontsize="medium")
        for smp, m, std, ax in zip(samples, marginals.mean, marginals.std, ax_col):
            ax.plot(ts, smp.T, color=f"C{i}", linewidth=1.0)
            ax.fill_between(ts, m - 2 * std, m + 2 * std, color=f"C{i}", alpha=0.25)

    axes[0][0].set_ylabel("State", fontsize="medium")
    axes[1][0].set_ylabel("Velocity", fontsize="medium")
    axes[2][0].set_ylabel("Acceleration", fontsize="medium")
    plt.show()


def sample_prior(vf_prior, *, ssm, tcoeffs_mean, tcoeffs_std, grid, num_samples):
    """Build a function that samples a prior and evaluates its marginals on a grid."""

    @jax.jit
    def sample(key):
        prior = ssm.prior_exponential_diffuse(vf_prior, tcoeffs_mean, tcoeffs_std)
        mseq = probdiffeq.MarkovSequence.from_grid(prior, grid=grid, reverse=False)
        samples = mseq.sample(key, shape=(num_samples,))
        marginals = mseq.evaluate_marginals()
        return samples, marginals

    return sample


if __name__ == "__main__":
    main()
