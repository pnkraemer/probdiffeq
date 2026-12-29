"""Assert that solvers preserve float32 inputs when jax_enable_x64 is enabled."""

import jax
import jax.numpy as jnp

from probdiffeq import ivpsolve, probdiffeq
from probdiffeq.backend import func, random, testing, tree


def _assert_all_floating_leaves_have_dtype(pytree, expected_dtype) -> None:
    """Assert that every floating-point leaf in a PyTree has the expected dtype."""
    for leaf in tree.tree_leaves(pytree):
        if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.floating):
            assert leaf.dtype == expected_dtype


def _make_nonautonomous_ode():
    """Construct a simple non-autonomous first-order test ODE."""

    @probdiffeq.ode
    def vf(y, /, *, t):
        return 0.5 * t * (1.0 - y)

    return vf


@testing.parametrize(
    "ssm_factory",
    [
        probdiffeq.state_space_model_dense,
        probdiffeq.state_space_model_isotropic,
        probdiffeq.state_space_model_blockdiag,
    ],
)
def test_priors_and_transitions_preserve_float32_under_x64(ssm_factory) -> None:
    """Assert that priors and transitions preserve float32 under x64=True."""
    with jax.enable_x64(True):
        vf = _make_nonautonomous_ode()
        u0 = jnp.asarray([0.1, 0.2], dtype=jnp.float32)
        t0 = jnp.float32(0.0)
        tcoeffs, _ = probdiffeq.jetexpand_ode_padded_scan(num=2)(vf, (u0,), t=t0)

        ssm = ssm_factory()
        if isinstance(ssm, probdiffeq.state_space_model_isotropic):
            is_exact = [jnp.array(True), jnp.array(False), jnp.array(True)]
            output_scale = 1.0
        else:
            is_exact = [
                jnp.array([True, False]),
                jnp.array([False, True]),
                jnp.array([True, True]),
            ]
            output_scale = jnp.asarray([1.0, 1.0], dtype=jnp.float32)

        prior = ssm.prior_wiener_integrated(
            tcoeffs, is_exact=is_exact, output_scale=output_scale, diffuse_derivatives=1
        )
        _assert_all_floating_leaves_have_dtype(prior, jnp.float32)

        scale = prior.init.prototype_output_scale_calibrated()
        transition = prior.transition(dt=0.1, output_scale=scale)
        _assert_all_floating_leaves_have_dtype(transition, jnp.float32)


def test_dense_exponential_priors_preserve_float32_under_x64() -> None:
    """Assert that IOUP and Matern priors preserve float32 under x64=True."""
    with jax.enable_x64(True):
        vf = _make_nonautonomous_ode()
        u0 = jnp.asarray([0.1, 0.2], dtype=jnp.float32)
        tcoeffs, _ = probdiffeq.jetexpand_ode_padded_scan(num=2)(
            vf, (u0,), t=jnp.float32(0.0)
        )
        output_scale = jnp.asarray([1.0, 1.0], dtype=jnp.float32)

        ssm = probdiffeq.state_space_model_dense()
        for prior in [
            ssm.prior_ornstein_uhlenbeck_integrated(
                lambda s: -0.5 * s, tcoeffs, output_scale=output_scale
            ),
            ssm.prior_matern(1.5, tcoeffs, output_scale=output_scale),
        ]:
            _assert_all_floating_leaves_have_dtype(prior, jnp.float32)
            scale = prior.init.prototype_output_scale_calibrated()
            transition = prior.transition(dt=jnp.float32(0.1), output_scale=scale)
            _assert_all_floating_leaves_have_dtype(transition, jnp.float32)


@testing.parametrize(
    "ssm_factory",
    [
        probdiffeq.state_space_model_dense,
        probdiffeq.state_space_model_isotropic,
        probdiffeq.state_space_model_blockdiag,
    ],
)
@testing.parametrize(
    "solver_factory",
    [probdiffeq.solver, probdiffeq.solver_mle, probdiffeq.solver_dynamic],
)
@testing.parametrize(
    "strategy_factory",
    [probdiffeq.strategy_filter, probdiffeq.strategy_smoother_fixedinterval],
)
def test_fixed_grid_preserves_float32_under_x64(
    ssm_factory, solver_factory, strategy_factory
) -> None:
    """Assert that fixed-grid solves preserve float32 across SSMs and solvers."""
    with jax.enable_x64(True):
        vf = _make_nonautonomous_ode()
        u0 = jnp.asarray([0.1], dtype=jnp.float32)
        grid = jnp.linspace(0.0, 1.0, 6, dtype=jnp.float32)
        tcoeffs, _ = probdiffeq.jetexpand_ode_padded_scan(num=1)(vf, (u0,), t=grid[0])

        ssm = ssm_factory()
        prior = ssm.prior_wiener_integrated(tcoeffs)
        constraint = ssm.constraint_ode_ts0(vf)
        slv = solver_factory(strategy=strategy_factory(), constraint=constraint)

        sol = func.jit(ivpsolve.solve_fixed_grid(solver=slv))(prior, grid=grid)
        _assert_all_floating_leaves_have_dtype(sol, jnp.float32)

        offgrid = slv.offgrid_marginals(jnp.float32(0.5), solution=sol)
        _assert_all_floating_leaves_have_dtype(offgrid, jnp.float32)


@testing.parametrize(
    "ssm_factory",
    [
        probdiffeq.state_space_model_dense,
        probdiffeq.state_space_model_isotropic,
        probdiffeq.state_space_model_blockdiag,
    ],
)
def test_adaptive_solvers_preserve_float32_under_x64(ssm_factory) -> None:
    """Assert that adaptive save_at and terminal_values preserve float32 under x64."""
    with jax.enable_x64(True):
        vf = _make_nonautonomous_ode()
        u0 = jnp.asarray([0.1, 0.2], dtype=jnp.float32)
        grid = jnp.linspace(0.0, 1.0, 5, dtype=jnp.float32)
        tcoeffs, _ = probdiffeq.jetexpand_ode_padded_scan(num=2)(vf, (u0,), t=grid[0])

        ssm = ssm_factory()
        prior = ssm.prior_wiener_integrated(tcoeffs)
        constraint = ssm.constraint_ode_ts1(vf)
        strategy = probdiffeq.strategy_smoother_fixedpoint()
        slv = probdiffeq.solver_mle(strategy=strategy, constraint=constraint)
        error = probdiffeq.error_residual_std(constraint=constraint)
        control = ivpsolve.control_proportional_integral()

        dt0 = ivpsolve.dt0_adaptive(
            vf, (u0,), t0=grid[0], error_contraction_rate=3, rtol=1e-3, atol=1e-3
        )
        assert dt0.dtype == jnp.float32

        solve_at = func.jit(
            ivpsolve.solve_adaptive_save_at(solver=slv, error=error, control=control)
        )
        sol_at = solve_at(prior, save_at=grid, atol=1e-3, rtol=1e-3, dt0=dt0)
        _assert_all_floating_leaves_have_dtype(sol_at, jnp.float32)

        # Default Python-float dt0=0.1 and terminal-values Python-float t0/t1
        solve_tv = func.jit(
            ivpsolve.solve_adaptive_terminal_values(
                solver=slv, error=error, control=control
            )
        )
        sol_tv = solve_tv(prior, t0=0.0, t1=1.0, atol=1e-3, rtol=1e-3)
        _assert_all_floating_leaves_have_dtype(sol_tv, jnp.float32)

        # Post-solve sampling, logpdf, multivariate conversion, and LML losses
        key = random.prng_key(seed=0)
        _assert_all_floating_leaves_have_dtype(
            sol_at.solution_full.posterior.sample(key, shape=(2,)), jnp.float32
        )
        _assert_all_floating_leaves_have_dtype(sol_tv.u.sample_tree(key), jnp.float32)
        _assert_all_floating_leaves_have_dtype(
            sol_tv.u.logpdf_tree(sol_tv.u.mean), jnp.float32
        )
        _assert_all_floating_leaves_have_dtype(
            sol_tv.u.to_multivariate_normal(), jnp.float32
        )

        lml_tv = probdiffeq.loss_lml_terminal_values()
        std_tv = jnp.ones_like(sol_tv.u.std[0]) * jnp.float32(1e-2)
        _assert_all_floating_leaves_have_dtype(
            lml_tv(sol_tv.u.mean[0], marginals=sol_tv.u, std=std_tv), jnp.float32
        )

        lml_ts = probdiffeq.loss_lml_timeseries()
        std_ts = jnp.ones_like(sol_at.u.std[0]) * jnp.float32(1e-2)
        _assert_all_floating_leaves_have_dtype(
            lml_ts(
                sol_at.u.mean[0], posterior=sol_at.solution_full.posterior, std=std_ts
            ),
            jnp.float32,
        )


def test_jet_expansion_and_lift_preserve_float32_under_x64() -> None:
    """Assert that jet expansion algorithms and jet_lift preserve float32 under x64."""
    with jax.enable_x64(True):
        vf = _make_nonautonomous_ode()
        u0 = jnp.asarray([0.1, 0.2], dtype=jnp.float32)

        for t0 in (0.0, jnp.float32(0.0)):
            for alg in [
                probdiffeq.jetexpand_ode_padded_scan(num=3),
                probdiffeq.jetexpand_ode_unroll(num=3),
                probdiffeq.jetexpand_ode_via_jvp(num=3),
                probdiffeq.jetexpand_ode_doubling_unroll(num_doublings=2),
            ]:
                tcoeffs, _ = func.jit(lambda x, t, a=alg: a(vf, (x,), t=t))(u0, t0)
                _assert_all_floating_leaves_have_dtype(tcoeffs, jnp.float32)

        tcoeffs, _ = probdiffeq.jetexpand_ode_padded_scan(num=3)(
            vf, (u0,), t=jnp.float32(0.0)
        )
        vf_lifted = vf.jet_lift(lift_by=2)
        for t0 in (0.0, jnp.float32(0.0)):
            out = vf_lifted.vector_field(jet_coords=tcoeffs, t=t0)
            _assert_all_floating_leaves_have_dtype(out, jnp.float32)


def test_float64_inputs_remain_float64_under_x64() -> None:
    """Assert that float64 inputs still produce float64 solutions when x64 is enabled."""
    with jax.enable_x64(True):
        vf = _make_nonautonomous_ode()
        u0 = jnp.asarray([0.1, 0.2], dtype=jnp.float64)
        grid = jnp.linspace(0.0, 1.0, 5, dtype=jnp.float64)
        tcoeffs, _ = probdiffeq.jetexpand_ode_padded_scan(num=2)(vf, (u0,), t=grid[0])

        ssm = probdiffeq.state_space_model_dense()
        prior = ssm.prior_wiener_integrated(tcoeffs)
        slv = probdiffeq.solver_mle(
            strategy=probdiffeq.strategy_smoother_fixedinterval(),
            constraint=ssm.constraint_ode_ts0(vf),
        )
        sol = func.jit(ivpsolve.solve_fixed_grid(solver=slv))(prior, grid=grid)
        _assert_all_floating_leaves_have_dtype(sol, jnp.float64)
