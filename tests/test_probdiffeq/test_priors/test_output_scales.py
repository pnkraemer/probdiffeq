"""Tests for output scales."""

from probdiffeq import probdiffeq
from probdiffeq.backend import np, structs, testing, tree
from probdiffeq.backend.typing import Callable


@structs.dataclass
class ScaleShapeRules:
    """Configuration for the output-scale test cases."""

    ssm_factory: Callable
    prior: Callable
    ode: tuple
    base: tuple
    calibrated: tuple
    base_baddies: list[tuple]
    calibrated_baddies: list[tuple]


def scale_rules_iwp_dense() -> ScaleShapeRules:
    """Output scale shape rules for the IWP with the dense state space model."""

    def prior(ssm, tcoeffs, **kw):
        return ssm.prior_wiener_integrated(tcoeffs, **kw)

    return ScaleShapeRules(
        ssm_factory=probdiffeq.state_space_model_dense,
        prior=prior,
        ode=(1, 1),
        base=(1, 1),
        calibrated=(),
        base_baddies=[(), (1,)],
        calibrated_baddies=[(1,), (1, 1)],
    )


def scale_rules_ioup_dense() -> ScaleShapeRules:
    """Output scale shape rules for the IOUP with the dense state space model."""

    def linop(s):
        return tree.tree_map(np.zeros_like, s)

    def prior(ssm, tcoeffs, **kw):
        return ssm.prior_ornstein_uhlenbeck_integrated(linop, tcoeffs, **kw)

    return ScaleShapeRules(
        ssm_factory=probdiffeq.state_space_model_dense,
        prior=prior,
        ode=(1,),
        base=(1,),
        calibrated=(),
        base_baddies=[(), (1, 1)],
        calibrated_baddies=[(1,), (1, 1)],
    )


def scale_rules_iwp_blockdiag() -> ScaleShapeRules:
    """Output scale shape rules for the IWP with the blockdiag state space model."""

    def prior(ssm, tcoeffs, **kw):
        return ssm.prior_wiener_integrated(tcoeffs, **kw)

    return ScaleShapeRules(
        ssm_factory=probdiffeq.state_space_model_blockdiag,
        prior=prior,
        ode=(1, 1),
        base=(1, 1),
        calibrated=(1,),
        base_baddies=[(), (1,)],
        calibrated_baddies=[(), (1, 1)],
    )


def scale_rules_iwp_isotropic() -> ScaleShapeRules:
    """Output scale shape rules for the IWP with the isotropic state space model."""

    def prior(ssm, tcoeffs, **kw):
        return ssm.prior_wiener_integrated(tcoeffs, **kw)

    return ScaleShapeRules(
        ssm_factory=probdiffeq.state_space_model_isotropic,
        prior=prior,
        ode=(1, 1),
        base=(),
        calibrated=(),
        base_baddies=[(1,), (1, 1)],
        calibrated_baddies=[(1,), (1, 1)],
    )


parametrize_scale_rules = testing.parametrize(
    "rules_factory",
    [
        scale_rules_iwp_dense,
        scale_rules_ioup_dense,
        scale_rules_iwp_blockdiag,
        scale_rules_iwp_isotropic,
    ],
)


@parametrize_scale_rules
def test_output_scales_covariances_scaled_correctly_default(rules_factory: Callable):
    """Assert that transition covariances scale correctly with the default output scale."""
    rules = rules_factory()
    # Test that the transition covariances are scaled correctly
    ssm = rules.ssm_factory()

    # 1d problem, but "unusual" shapes. Values don't matter.
    tcoeffs = [np.ones(rules.ode), np.ones(rules.ode)]
    iwp = rules.prior(ssm, tcoeffs)
    cond = iwp.transition(dt=1.0, output_scale=np.ones(rules.calibrated))
    Q_expected = 1.0 / np.asarray([[3.0, 2.0], [2.0, 1.0]])

    _, cov = cond.noise.to_multivariate_normal()
    assert testing.allclose(cov, Q_expected)


@parametrize_scale_rules
def test_output_scales_covariances_scaled_correctly_custom(rules_factory: Callable):
    """Assert that transition covariances scale correctly with a custom base output scale."""
    rules = rules_factory()
    # Test that the transition covariances are scaled correctly
    ssm = rules.ssm_factory()

    # 1d problem, but "unusual" shapes. Values don't matter.
    tcoeffs = [np.ones(rules.ode), np.ones(rules.ode)]
    scale = 123.45 * np.ones(rules.base)
    iwp = rules.prior(ssm, tcoeffs, output_scale=scale)

    cond = iwp.transition(dt=1.0, output_scale=9.876 * np.ones(rules.calibrated))
    Q_expected = (9.876 * 123.45) ** 2.0 * 1.0 / np.asarray([[3.0, 2.0], [2.0, 1.0]])
    _, cov = cond.noise.to_multivariate_normal()
    assert testing.allclose(cov, Q_expected)


@parametrize_scale_rules
def test_output_scales_wrong_shape_raises_error_at_construction(
    rules_factory: Callable,
):
    """Assert that a wrong output scale shape raises a ValueError at prior construction."""
    rules = rules_factory()
    ssm = rules.ssm_factory()

    # Sanity check: assert that the same error does not happen with the correct shape
    tcoeffs = [np.ones(rules.ode), np.ones(rules.ode)]
    _ = rules.prior(ssm, tcoeffs, output_scale=np.ones(rules.base))

    # Test that for the wrong shape or type, an error is raised during construction
    for shapes in rules.base_baddies:
        scale = 123.45 * np.ones(shapes)
        with testing.raises(ValueError, match="wrong shape"):
            _ = rules.prior(ssm, tcoeffs, output_scale=scale)


@parametrize_scale_rules
def test_output_scales_wrong_shape_raises_error_at_calling(rules_factory: Callable):
    """Assert that a wrong output scale shape raises a ValueError when calling the transition."""
    rules = rules_factory()
    ssm = rules.ssm_factory()

    tcoeffs = [np.ones(rules.ode), np.ones(rules.ode)]
    iwp = rules.prior(ssm, tcoeffs)

    # Sanity check: assert that the same error does not happen with the correct shape
    _ = iwp.transition(dt=1.0, output_scale=np.ones(rules.calibrated))

    for shapes in rules.calibrated_baddies:
        with testing.raises(ValueError, match="wrong shape"):
            _ = iwp.transition(dt=1.0, output_scale=np.ones(shapes))


@parametrize_scale_rules
def test_output_scales_wrong_type_raises_error(rules_factory: Callable):
    """Assert that an unexpected pytree structure raises a TypeError at prior construction."""
    rules = rules_factory()
    ssm = rules.ssm_factory()

    # Sanity check: assert that the same error does not happen with the correct shape
    tcoeffs = [{"u": np.ones(rules.ode)}, {"u": np.ones(rules.ode)}]

    # output scale should inherit pytree structure
    if isinstance(ssm, probdiffeq.state_space_model_isotropic):
        scale_good = np.ones(rules.base)  # bad: not a dict
        scale_bad = {"u": scale_good}  # good: dict
    else:
        scale_bad = np.ones(rules.base)  # bad: not a dict
        scale_good = {"u": scale_bad}  # good: dict

    _ = rules.prior(ssm, tcoeffs, output_scale=scale_good)

    # Test that for the wrong shape or type, an error is raised during construction
    with testing.raises(TypeError, match="unexpected PyTree structure"):
        _ = rules.prior(ssm, tcoeffs, output_scale=scale_bad)
