from probdiffeq._probdiffeq import problems, ssm_impl_api, taylor_points, utilities
from probdiffeq.backend import func, linalg, np, random, structs, tree
from probdiffeq.backend.typing import Any, Array, Sequence, TypeVar
from probdiffeq.util import cholesky_util

__all__ = ["state_space_model_blockdiag"]


C = TypeVar("C", bound=Sequence)
"""A type-variable for Sequence types.

For example, this variable is used to type Taylor coefficients.
"""


class BlockDiagLatentCond(ssm_impl_api.AbstractLatentCond):
    """Block-diagonal implementation of LatentCond operations."""

    def apply_flat(self, x, /):
        def apply_unbatch(s, c):
            s = c.to_latent * s
            m_new = c.to_observed * (c.A @ s + c.noise.mean_flat)
            c_new = np.abs(c.to_observed[:, None]) * c.noise.cholesky_flat
            return BlockDiagNormal(m_new, c_new, self.noise.tree_flatten)

        return func.vmap(apply_unbatch)(x, self)

    def marginalise(self, rv, /):
        matrix, noise = self.A, self.noise
        assert matrix.ndim == 3
        mean = self.to_latent * rv.mean_flat
        cholesky = np.abs(self.to_latent[:, :, None]) * rv.cholesky_flat

        mean_marg = np.einsum("ijk,ik->ij", matrix, mean) + noise.mean_flat

        chol1 = _transpose(matrix @ cholesky)
        chol2 = _transpose(noise.cholesky_flat)
        R_stack = (chol1, chol2)
        cholesky = func.vmap(cholesky_util.sum_of_sqrtm_factors)(R_stack)

        mean_new = self.to_observed * mean_marg
        cholesky_new = np.abs(self.to_observed[:, :, None]) * _transpose(cholesky)
        return BlockDiagNormal(mean_new, cholesky_new, self.noise.tree_flatten)

    def merge(self, other: "BlockDiagLatentCond", /) -> "BlockDiagLatentCond":
        # self = cond1 (outer), other = cond2 (inner)
        T = self.to_latent * other.to_observed

        A1, A2 = self.A, T[:, :, None] * other.A
        g = func.vmap(lambda a, b: a @ b)(A1, A2)

        m1, m2 = T * other.noise.mean_flat, self.noise.mean_flat
        xi = func.vmap(lambda a, b, c: a @ b + c)(A1, m1, m2)

        C1, C2 = (
            self.noise.cholesky_flat,
            np.abs(T[:, :, None]) * other.noise.cholesky_flat,
        )
        R1 = _transpose(func.vmap(lambda a, b: a @ b)(A1, C2))
        R2 = _transpose(C1)
        Xi = func.vmap(cholesky_util.sum_of_sqrtm_factors)((R1, R2))
        Xi = _transpose(Xi)

        noise = BlockDiagNormal(xi, Xi, self.noise.tree_flatten)
        return BlockDiagLatentCond(
            g, noise, to_latent=other.to_latent, to_observed=self.to_observed
        )

    def revert(self, rv, /, *, solve_triu):
        mean = self.to_latent * rv.mean_flat
        cholesky = np.abs(self.to_latent[:, :, None]) * rv.cholesky_flat

        rv_chol_upper = _transpose(cholesky)
        noise_chol_upper = _transpose(self.noise.cholesky_flat)
        A_rv_chol_upper = _transpose(self.A @ cholesky)

        revert_conditional = func.partial(
            cholesky_util.revert_conditional, solve_triu=solve_triu
        )
        revert_vmap = func.vmap(revert_conditional)
        r_obs, (r_cor, gain) = revert_vmap(
            A_rv_chol_upper, rv_chol_upper, noise_chol_upper
        )
        cholesky_obs = np.transpose(r_obs, axes=(0, 2, 1))
        cholesky_cor = np.transpose(r_cor, axes=(0, 2, 1))

        mean_observed = (self.A @ mean[..., None])[..., 0] + self.noise.mean_flat
        mean_corrected = mean - (gain @ (mean_observed[..., None]))[..., 0]
        corrected = BlockDiagNormal(mean_corrected, cholesky_cor, rv.tree_flatten)
        bwd = BlockDiagLatentCond(
            gain,
            corrected,
            to_latent=1 / self.to_observed,
            to_observed=1 / self.to_latent,
        )

        mean_observed = self.to_observed * mean_observed
        cholesky_observed = np.abs(self.to_observed[:, :, None]) * cholesky_obs
        observed = BlockDiagNormal(
            mean_observed, cholesky_observed, self.noise.tree_flatten
        )
        return observed, bwd

    def preconditioner_apply(self, /):
        A = self.to_observed[:, :, None] * self.A * self.to_latent[:, None, :]
        mean = self.to_observed * self.noise.mean_flat
        cholesky = np.abs(self.to_observed[:, :, None]) * self.noise.cholesky_flat
        noise = BlockDiagNormal(mean, cholesky, self.noise.tree_flatten)
        to_observed = np.ones_like(self.to_observed)
        to_latent = np.ones_like(self.to_latent)
        return BlockDiagLatentCond(
            A, noise, to_observed=to_observed, to_latent=to_latent
        )


BlockDiagLatentCond._register_as_pytree()


def _transpose(matrix):
    return np.transpose(matrix, axes=(0, 2, 1))


class BlockDiagOdeTs0(ssm_impl_api.AbstractOde):
    """Block-diagonal ODE linearization via TS0 (zeroth-degree Taylor series: evaluate at the prior mean, no Jacobian)."""

    def init_linearization(self) -> None:
        return None

    def linearize(self, rv, state: None, *, damp: float, t):
        del state

        fx = self.ode.vector_field(
            jet_coords=rv.mean[: self.ode.num_tcoeffs_in_args], t=t
        )
        fx = tree.tree_map(lambda s: -s, fx)
        bias = BlockDiagNormal.from_dirac(fx, damp=damp)

        def derivative_selector(s):
            return s[np.asarray(self.ode.tcoeff_indices_output), ...]

        linop = func.vmap(func.jacrev(derivative_selector))(rv.mean_flat)

        cond = BlockDiagLatentCond.from_linop_and_noise(linop, bias)
        return cond, None


class BlockDiagResidual(ssm_impl_api.AbstractResidual):
    """Block-diagonal residual linearization via TS1."""

    def init_linearization(self):
        return self.residual.jacobian.init_jacobian_handler()

    def linearize(self, rv, state, *, damp: float, t):
        # Understand the output pytree structure
        jet_coords = rv.mean[: self.residual.num_tcoeffs_in_args]
        output_like = func.eval_shape(
            self.residual.residual_function, jet_coords=jet_coords, t=t
        )
        output_like = tree.tree_map(np.zeros_like, output_like)
        rv_output = BlockDiagNormal.from_dirac(output_like, damp=0.0)

        def residual_flat(u):
            u_tree = rv.tree_flatten.unflatten_array(u.T)
            u_tree = u_tree[: self.residual.num_tcoeffs_in_args]
            r_tree = self.residual.residual_function(jet_coords=u_tree, t=t)
            return rv_output.tree_flatten.flatten_tree(r_tree).T

        fx, J_diag, state = self.residual.jacobian.calculate_diagonal_along_d(
            residual_flat, rv.mean_flat.T, state
        )

        # Jacobian objects work with (n, d) arrays but block-diagonal models with (d, n) arrays
        fx = fx.T

        # J_diag.shape = (d, 1, n), fx.shape = (d, 1)
        linop = J_diag
        diff = np.einsum("din,dn->di", linop, rv.mean_flat)
        fx = fx - diff

        fx = rv_output.tree_flatten.unflatten_array(fx)
        bias = BlockDiagNormal.from_dirac(fx, damp=damp)
        cond = BlockDiagLatentCond.from_linop_and_noise(linop, bias)
        return cond, state


@structs.dataclass
class BlockDiagTreeFlatten(ssm_impl_api.AbstractTreeFlatten):
    """Flattening information for block-diagonal random variables."""

    # The treedef of the target
    treedef: Any

    # A map that unravels each leaf. Note that this is not the same
    # as unravelling each Taylor coefficient, because the Taylor coefficients
    # themselves can be pytrees, whereas the leaves are always arrays.
    # The below function exclusively reshapes arrays
    unravel_leaf: Any

    def flatten_tree(self, x):
        leaves = tree.tree_leaves_depth_one(x)
        leaves_flat = [tree.ravel_pytree(s)[0] for s in leaves]
        return np.stack(leaves_flat).T

    def unflatten_array(self, x):
        x_tree = tree.tree_unflatten(self.treedef, [*x.T])
        return tree.tree_map(self.unravel_leaf, x_tree)

    @classmethod
    def from_example(cls, x):
        leaves, treedef = tree.tree_flatten_depth_one(x)
        _, unravel_leaf = tree.ravel_pytree(leaves[0])
        return cls(treedef, unravel_leaf)


class BlockDiagNormal(ssm_impl_api.AbstractTreeNormal[BlockDiagTreeFlatten]):
    """Construct a block-diagonal normal distribution.

    This assumes that the pytree is of the form [M_1, ..., M_{num_coeffs}],
    where each M_i is a pytree of the same structure.

    Shapes:
    - mean: (d, num_coeffs)
    - cholesky: (d, num_coeffs, num_coeffs)

    where d is the number of elements in each M.

    """

    @classmethod
    def from_dirac(cls, mean, *, damp):
        utilities.verify_taylor_coefficient_pytree(mean)

        std = tree.tree_map(lambda s: damp * np.ones_like(s), mean)
        return BlockDiagNormal.from_mean_and_std(mean, std)

    @classmethod
    def from_mean_and_std(cls, mean, std):
        utilities.verify_taylor_coefficient_pytree(mean)
        utilities.verify_taylor_coefficient_pytree(std)

        tree_flatten = BlockDiagTreeFlatten.from_example(mean)

        loc_flat = tree_flatten.flatten_tree(mean)
        scale_flat = tree_flatten.flatten_tree(std)
        num_coeffs = len(mean)

        # Promote std into covariance matrix and apply damping
        num_coeffs = len(mean)
        d = np.ones((num_coeffs,), dtype=loc_flat.dtype)

        cholesky = linalg.diagonal_matrix(d)
        cholesky_flat = scale_flat[..., None] * cholesky[None, ...]
        return cls(loc_flat, cholesky_flat, tree_flatten)

    @property
    def mean(self):
        return self._mean_batched()

    def _mean_batched(self):
        if self.mean_flat.ndim > 2:
            return func.vmap(BlockDiagNormal._mean_batched)(self)

        return self.tree_flatten.unflatten_array(self.mean_flat)

    @property
    def std(self):
        return self._std_batched()

    def _std_batched(self):
        if self.mean_flat.ndim > 2:
            return func.vmap(BlockDiagNormal._std_batched)(self)

        std_flat = func.vmap(func.vmap(linalg.vector_norm))(self.cholesky_flat)
        return self.tree_flatten.unflatten_array(std_flat)

    def residual_whitened_rms_tree(self, u, /):
        # todo: add sth like an "axis" argument to make it more obvious
        # to a user that this one here is vector-valued?

        # assumes rv.chol = (d,1,1)
        # return array of norms! See calibration
        u_latent = self.tree_flatten.flatten_tree(u)
        return self.residual_whitened_rms_flat(u_latent)

    def residual_whitened_rms_flat(self, u_latent, /):

        def rms_scalar(u, m, c):
            dx = u - m
            w = linalg.solve_tril(c, dx)
            return linalg.vector_norm(w) / np.sqrt(m.size)

        return func.vmap(rms_scalar)(u_latent, self.mean_flat, self.cholesky_flat)

    def rescale_cholesky(self, factor, /):
        cholesky = factor[..., None, None] * self.cholesky_flat
        return BlockDiagNormal(self.mean_flat, cholesky, self.tree_flatten)

    def logpdf_tree(self, u, /):
        u_latent = self.tree_flatten.flatten_tree(u)
        return self.logpdf_flat(u_latent)

    def logpdf_flat(self, u_latent, /):
        return np.sum(func.vmap(BlockDiagNormal.logpdf_scalar_flat)(self, u_latent))

    def logpdf_scalar_flat(self, u):
        cholesky = linalg.qr_r(self.cholesky_flat.T).T

        dx = u - self.mean_flat
        w = linalg.solve_triu(cholesky.T, dx, trans="T")

        maha_term = linalg.vector_dot(w, w)

        diagonal = linalg.diagonal_along_axis(cholesky, axis1=-1, axis2=-2)
        slogdet = np.sum(np.log(np.abs(diagonal)))
        logdet_term = 2.0 * slogdet
        return -0.5 * (logdet_term + maha_term + u.size * np.log(np.pi() * 2))

    def to_multivariate_normal(self):
        if self.mean_flat.ndim > 2:
            return func.vmap(BlockDiagNormal.to_multivariate_normal)(self)

        mean = np.reshape(self.mean_flat.T, (-1,))

        *_, d, n = self.mean_flat.shape
        cov_full = linalg.einsum(
            "dnm,dt->ndmt", self._cov_dense(), np.eye(d, dtype=self.mean_flat.dtype)
        )
        cov = cov_full.reshape((n * d, -1))
        return mean, cov

    def _cov_dense(self):
        if self.cholesky_flat.ndim > 2:
            return func.vmap(BlockDiagNormal._cov_dense)(self)
        return self.cholesky_flat @ self.cholesky_flat.T

    def sample_tree(self, key):
        if self.cholesky_flat.ndim > 3:
            d, *_ = self.cholesky_flat.shape
            keys = random.split(key, num=d)
            return func.vmap(BlockDiagNormal.sample_tree)(self, keys)

        sample_latent = self.sample_flat(key)
        return self.tree_flatten.unflatten_array(sample_latent)

    def sample_flat(self, key):
        if self.cholesky_flat.ndim > 3:
            d, *_ = self.cholesky_flat.shape
            keys = random.split(key, num=d)
            return func.vmap(BlockDiagNormal.sample_flat)(self, keys)

        d, _n, n = self.cholesky_flat.shape
        base = random.normal(key, shape=(d, n), dtype=self.mean_flat.dtype)
        return self.mean_flat + np.einsum("...jk,...k->...j", self.cholesky_flat, base)

    def identity_conditional(self) -> BlockDiagLatentCond:
        (d, ndim) = self.mean_flat.shape
        dtype = self.mean_flat.dtype
        m0 = np.zeros((d, ndim), dtype=dtype)
        c0 = np.zeros((d, ndim, ndim), dtype=dtype)
        noise = BlockDiagNormal(m0, c0, self.tree_flatten)
        matrix = (
            np.ones((d, 1, 1), dtype=dtype) * np.eye(ndim, ndim, dtype=dtype)[None, ...]
        )
        return BlockDiagLatentCond.from_linop_and_noise(matrix, noise)

    def prototype_output_scale_calibrated(self):
        single_flat, _ = tree.ravel_pytree(self.mean[0])
        # TODO: technically, these should be pytrees according
        # to the leaf structure, right?
        return np.ones(single_flat.shape, dtype=single_flat.dtype)

    def to_derivative(self, i, std):
        def select(a):
            return np.asarray([a[i]])

        (d, n) = self.mean_flat.shape
        dtype = self.mean_flat.dtype
        x = np.zeros((d, n), dtype=dtype)
        linop = func.vmap(func.jacrev(select))(x)

        u_like = tree.tree_map(np.zeros_like, self.mean[0])
        std = tree.tree_map(lambda s: np.asarray(s, dtype=dtype), std)
        noise = BlockDiagNormal.from_mean_and_std([u_like], [std])
        return BlockDiagLatentCond.from_linop_and_noise(linop, noise)

    @staticmethod
    def register_pytree_node() -> None:
        def flatten(normal):
            children = normal.mean_flat, normal.cholesky_flat
            aux = (normal.tree_flatten,)
            return children, aux

        def unflatten(aux, children):
            (tree_flatten,) = aux
            mean, cholesky = children
            return BlockDiagNormal(mean, cholesky, tree_flatten)

        tree.register_pytree_node(BlockDiagNormal, flatten, unflatten)


BlockDiagNormal.register_pytree_node()


class BlockDiagWienerIntegrated(ssm_impl_api.AbstractPrior):
    def __init__(self, init, output_scale, *, a, q_sqrtm, q0, tree_flatten, precon_fun):
        super().__init__(init, output_scale)
        self.a = a
        self.q_sqrtm = q_sqrtm
        self.q0 = q0
        self.tree_flatten = tree_flatten
        self.precon_fun = precon_fun

    def transition(self, *, dt: float, output_scale: Array) -> BlockDiagLatentCond:
        p, p_inv = self.precon_fun(dt)

        # TODO: for scalar models, the base-output-scale should be a scalar?!
        #       In other words, the output scale shape should be identical to the leaf shape?
        dtype = self.a.dtype
        output_scale = np.asarray(output_scale, dtype=dtype)
        if output_scale.shape != self.output_scale.shape:
            msg = "The output-scale has the wrong shape."
            msg += f" Expected: {output_scale.shape}."
            msg += f" Received: {self.output_scale.shape}."
            raise ValueError(msg)

        output_scale = self.output_scale * output_scale

        # Flatten the scale into something compatible with the flattened SSM
        (d,) = output_scale.shape

        mean = np.ones((d, 1), dtype=dtype) * self.q0[None, :]
        cholesky = (
            np.sqrt(np.abs(dt)) * output_scale[:, None, None] * self.q_sqrtm[None, :, :]
        )
        noise = BlockDiagNormal(mean, cholesky, self.tree_flatten)

        A_batch = np.ones((d, 1, 1), dtype=dtype) * self.a[None, :, :]
        p = np.ones((d, 1), dtype=dtype) * p[None, :]
        p_inv = np.ones((d, 1), dtype=dtype) * p_inv[None, :]
        return BlockDiagLatentCond(A_batch, noise, to_latent=p_inv, to_observed=p)

    @staticmethod
    def register_pytree():
        def flatten(iwp):
            children = (iwp.init, iwp.output_scale, iwp.a, iwp.q_sqrtm, iwp.q0)
            aux = (iwp.tree_flatten, iwp.precon_fun)
            return children, aux

        def unflatten(aux, children):
            tf, precon_fun = aux
            init, output_scale, a, q_sqrtm, q0 = children
            return BlockDiagWienerIntegrated(
                init,
                output_scale,
                a=a,
                q_sqrtm=q_sqrtm,
                q0=q0,
                tree_flatten=tf,
                precon_fun=precon_fun,
            )

        tree.register_pytree_node(BlockDiagWienerIntegrated, flatten, unflatten)


BlockDiagWienerIntegrated.register_pytree()


class state_space_model_blockdiag(ssm_impl_api.StateSpaceModel):
    """Implementation of block-diagonal SSM constructors."""

    def prior_wiener_integrated(
        self,
        tcoeffs_mean: C,
        /,
        *,
        is_exact: C | bool = True,
        inexact_eps: float = 1e-6,
        diffuse_derivatives: int = 0,
        diffuse_eps: float = 1.0,
        output_scale: Array | None = None,
    ) -> BlockDiagWienerIntegrated:
        tcoeffs_std = self._tcoeffs_standard_deviation(
            tcoeffs_mean, is_exact=is_exact, inexact_eps=inexact_eps
        )
        return self.prior_wiener_integrated_diffuse(
            tcoeffs_mean,
            tcoeffs_std,
            diffuse_derivatives=diffuse_derivatives,
            diffuse_eps=diffuse_eps,
            output_scale=output_scale,
        )

    def prior_wiener_integrated_diffuse(
        self,
        tcoeffs_mean: C,
        tcoeffs_std: C,
        /,
        *,
        diffuse_derivatives: int = 0,
        diffuse_eps: float = 1.0,
        output_scale: Array | None = None,
    ) -> BlockDiagWienerIntegrated:
        if diffuse_derivatives > 0:
            tcoeffs_mean, tcoeffs_std = self._add_diffuse_derivatives(
                tcoeffs_mean,
                tcoeffs_std,
                diffuse_derivatives=diffuse_derivatives,
                diffuse_eps=diffuse_eps,
            )

        # Construct the initial variable from the mean and std
        init = BlockDiagNormal.from_mean_and_std(tcoeffs_mean, tcoeffs_std)
        dtype = init.mean_flat.dtype

        single_flat, single_unravel = tree.ravel_pytree(tcoeffs_mean[0])
        coeff_like = np.ones_like(single_flat)
        output_scale_expected = single_unravel(coeff_like)

        if output_scale is None:
            output_scale = output_scale_expected
        else:
            expected_structure = tree.tree_structure(output_scale_expected)
            received_structure = tree.tree_structure(output_scale)
            if expected_structure != received_structure:
                msg = "The 'output_scale' argument has an unexpected PyTree structure."
                msg += f" Expected: {expected_structure}."
                msg += f" Received: {received_structure}."
                raise TypeError(msg)

            output_scale = tree.tree_map(
                lambda s: np.asarray(s, dtype=dtype), output_scale
            )

            def shape_equal(A, B):
                return tree.tree_map(lambda a, b: np.shape(a) == np.shape(b), A, B)

            if not tree.tree_all(shape_equal(output_scale, output_scale_expected)):
                msg = "The output-scale has the wrong shape."
                msg += f" Expected: {tree.tree_map(np.shape, output_scale_expected)}."
                msg += f" Received: {output_scale.shape}."
                raise ValueError(msg)

        output_scale, _ = tree.ravel_pytree(output_scale)

        num_derivatives = len(tcoeffs_mean) - 1
        a, q_sqrtm = utilities.system_matrices_1d_iwp(num_derivatives, dtype=dtype)
        q0 = np.zeros((num_derivatives + 1,), dtype=dtype)
        tf = BlockDiagTreeFlatten.from_example(tcoeffs_mean)
        precon_fun = utilities.preconditioner_taylor(num_derivatives, dtype=dtype)
        return BlockDiagWienerIntegrated(
            init,
            output_scale,
            a=a,
            q_sqrtm=q_sqrtm,
            q0=q0,
            tree_flatten=tf,
            precon_fun=precon_fun,
        )

    def prior_exponential(
        self,
        ode,
        tcoeffs_mean: C,
        /,
        *,
        is_exact: C | bool = True,
        inexact_eps: float = 1e-6,
        diffuse_derivatives: int = 0,
        diffuse_eps: float = 1.0,
        output_scale: Array | None = None,
    ):
        del ode, tcoeffs_mean, is_exact, inexact_eps, diffuse_derivatives
        del diffuse_eps, output_scale
        msg = "Block-diagonal exponential priors have not been implemented (yet.)."
        msg += " If you need them, reach out."
        raise NotImplementedError(msg)

    def prior_exponential_diffuse(
        self,
        ode,
        tcoeffs_mean: C,
        tcoeffs_std: C,
        /,
        *,
        diffuse_derivatives: int = 0,
        diffuse_eps: float = 1.0,
        output_scale: Array | None = None,
    ):
        del ode, tcoeffs_mean, tcoeffs_std, diffuse_derivatives
        del diffuse_eps, output_scale
        msg = "Block-diagonal exponential priors have not been implemented (yet.)."
        msg += " If you need them, reach out."
        raise NotImplementedError(msg)

    def constraint_ode_ts0(self, ode: problems.JetOde, /) -> BlockDiagOdeTs0:
        if not isinstance(ode, problems.JetOde):
            raise TypeError(ode)
        return BlockDiagOdeTs0(ode=ode)

    def constraint_residual(
        self,
        residual: problems.JetResidual,
        *,
        taylor_point: taylor_points.TaylorPoint | None = None,
    ) -> BlockDiagResidual:
        if not isinstance(residual, problems.JetResidual):
            raise TypeError(residual)
        if taylor_point is not None:
            raise NotImplementedError
        return BlockDiagResidual(residual)

    def _tcoeffs_standard_deviation(self, tcoeffs_mean, /, *, is_exact, inexact_eps):

        # Construct the initial std.
        # If is_exact is a boolean, copy the pytree structure from the mean
        # Otherwise, set the initial std element-wise.
        if isinstance(is_exact, bool):
            if is_exact:
                tcoeffs_std = tree.tree_map(np.zeros_like, tcoeffs_mean)
            else:

                def eps_like(s):
                    return inexact_eps * np.ones_like(s)

                tcoeffs_std = tree.tree_map(eps_like, tcoeffs_mean)
        else:

            def shape_compatible(A, B):
                return tree.tree_map(
                    lambda a, b: np.shape(a) in [(), np.shape(b)], A, B
                )

            if not tree.tree_all(shape_compatible(is_exact, tcoeffs_mean)):
                msg = "Input 'is_exact' has the wrong PyTree structure."
                msg += f" Expected: {tree.tree_map(np.shape, tcoeffs_mean)}."
                msg += f" Received: {tree.tree_map(np.shape, is_exact)}."
                raise ValueError(msg)

            is_exact_promoted = tree.tree_map(
                lambda a, b: a * np.ones(b.shape, dtype=bool), is_exact, tcoeffs_mean
            )

            def std_init(s: Array, like: Array) -> Array:
                if np.asarray(s).dtype != np.dtype(bool):
                    msg = "Boolean entries expected in `is_exact`."
                    msg += f" Received: dtype={np.dtype(s)}"
                    raise TypeError(msg)
                return np.where(
                    s,
                    np.asarray(0.0, dtype=like.dtype),
                    np.asarray(inexact_eps, dtype=like.dtype),
                )

            tcoeffs_std = tree.tree_map(std_init, is_exact_promoted, tcoeffs_mean)

        return tcoeffs_std

    def _add_diffuse_derivatives(
        self, tcoeffs_mean, tcoeffs_std, /, *, diffuse_derivatives, diffuse_eps
    ):
        # Always set the mean to zero (for now at least).
        zeros = tree.tree_map(np.zeros_like, tcoeffs_mean[0])
        tcoeffs_mean = [*tcoeffs_mean, *[zeros for _ in range(diffuse_derivatives)]]

        unknowns = tree.tree_map(
            lambda s: diffuse_eps * np.ones_like(s), tcoeffs_std[0]
        )
        tcoeffs_std = [*tcoeffs_std, *[unknowns for _ in range(diffuse_derivatives)]]
        return tcoeffs_mean, tcoeffs_std
