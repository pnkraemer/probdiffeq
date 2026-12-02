"""Tests for diffuse-derivative handling."""

from probdiffeq import probdiffeq
from probdiffeq.backend import func, np, testing


def prior_iwp_dense():
    """Construct an integrated Wiener process with a dense SSM."""
    ssm = probdiffeq.state_space_model_dense()
    return ssm.prior_wiener_integrated


def prior_iwp_isotropic():
    """Construct an integrated Wiener process with an isotropic SSM."""
    ssm = probdiffeq.state_space_model_isotropic()
    return ssm.prior_wiener_integrated


def prior_iwp_blockdiag():
    """Construct an integrated Wiener process with a blockdiagonal SSM."""
    ssm = probdiffeq.state_space_model_blockdiag()
    return ssm.prior_wiener_integrated


def prior_ioup_dense():
    """Construct an integrated OU process."""
    ssm = probdiffeq.state_space_model_dense()
    return func.partial(ssm.prior_ornstein_uhlenbeck_integrated, lambda s: s)


def prior_matern_dense():
    """Construct a Matern process."""
    ssm = probdiffeq.state_space_model_dense()
    return func.partial(ssm.prior_matern, 1.0)


@testing.parametrize(
    "prior_factory",
    [
        prior_iwp_dense,
        prior_iwp_isotropic,
        prior_iwp_blockdiag,
        prior_ioup_dense,
        prior_matern_dense,
    ],
)
def test_diffuse_derivatives_modify_mean_and_std_correctly(prior_factory) -> None:
    """Assert that diffuse initialisation sets the mean to known values and the std to eps for unknown derivatives."""
    prior = prior_factory()
    tcoeffs = [2.0, 3.0]
    iwp = prior(tcoeffs, diffuse_derivatives=3, diffuse_eps=123.0)
    assert testing.allclose(iwp.init.mean, [2.0, 3.0, 0.0, 0.0, 0.0])
    assert testing.allclose(iwp.init.std, [0.0, 0.0, 123.0, 123.0, 123.0])


def test_exponential_prior_verification_respects_diffuse_derivatives():
    """The jet-coords comparison in the exponential prior should respect diffuse_derivatives.

    See issue #894.
    """
    tcoeffs = [np.ones((3,))]  # one coefficient - rest via diffuse derivatives

    @func.partial(probdiffeq.ode_autonomous_order_arbitrary, num_tcoeffs_in_args=3)
    def vf_linear(u, du, ddu, /):
        del u
        del du
        return ddu

    ssm = probdiffeq.state_space_model_dense()

    msg = "does not match the Taylor"
    with testing.raises(TypeError, match=msg):  # should this be a value error?
        _ = ssm.prior_exponential(vf_linear, tcoeffs)  # fails

    _ = ssm.prior_exponential(vf_linear, tcoeffs, diffuse_derivatives=2)  # passes
