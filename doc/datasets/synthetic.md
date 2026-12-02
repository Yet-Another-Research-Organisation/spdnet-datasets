# Synthetic data

`spdnet_datasets.synthetic` generates SPD datasets whose class differences
are known, to study what a network or a batch normalization can separate.

```{dataset-preview} synthetic
```

## Generators

`ScaleMatrixGeneratorDiagonal`
: Each class has its own spectrum $\lambda^{(c)}$; a sample is
  $X = Q \operatorname{diag}(\lambda^{(c)}) Q^\top$ with a random rotation $Q$
  per sample. Classes differ only through their eigenvalues.

`ScaleMatrixGeneratorBlock`
: Same, with block-structured matrices.

`WishartGenerator`
: Each class has a scale matrix $\Sigma_c$ (a shared random SPD matrix,
  perturbed per class); samples are drawn from $\mathcal{W}(\Sigma_c, \nu)$
  (`discriminant_position="large"`) or the inverse Wishart (`"small"`).

## Controlling the spectrum

`generate_eigenvalues` builds the spectrum of each class:

- `max_value` and `conditioning` set the range
  $[\lambda_{\max} / \kappa, \lambda_{\max}]$;
- `mode` spaces the eigenvalues: `"geomspace"`, `"linspace"`, or
  `"constant"` (`n_discriminant` eigenvalues at the maximum, the others at the
  minimum);
- `n_discriminant` eigenvalues, at the large end, the small end or both
  (`discriminant_position`), are multiplied by
  $(1 + \texttt{class\_separation\_ratio})^{c}$ for class $c$.

```python
from spdnet_datasets.synthetic import ScaleMatrixGeneratorDiagonal, SimulationDataset

generator = ScaleMatrixGeneratorDiagonal(matrix_size=16, n_classes=3, seed=42)
data, labels, info = generator.generate_data(
    n_samples_per_class=120, max_value=100.0, conditioning=100.0,
    mode="geomspace", n_discriminant=2, discriminant_position="small",
)
dataset = SimulationDataset(data, labels)
```

`ExperimentConfig` and the grids of `synthetic.config` (`GRID_REGISTRY`,
`get_configs_for_grid`) describe the parameter sweeps of the batch
normalization study.

## Covariance series

`generate_series` (module `synthetic.series`) draws labelled series
$(\Sigma_0, \dots, \Sigma_{T-1})$ of $p \times p$ SPD tokens, for sequence
models. Geometry is affine-invariant; tangent vectors at $G$ are written in
orthonormal coordinates $\varphi_G$ of dimension $d = p(p+1)/2$, so that
$\|u\| = d_{AI}(G, \operatorname{Exp}_G(u))$.

1. **Trajectory.** $G(0)$ is a random SPD matrix of condition number
   `g0_cond`; $G(t)$ follows the geodesic from $G(0)$ along a random unit
   direction $v$, $G(t) = \operatorname{Exp}_{G(0)}\big(\tfrac{t}{T-1} L v\big)$,
   with $L$ = `trajectory_norm`.
2. **Class centres.** $G_i(t) = \operatorname{Exp}_{G(t)}(u_i(t))$, where the
   class vectors $u_i$ are drawn at $G(0)$ orthogonally to $v$ and
   parallel-transported to $G(t)$ (transport is an isometry: the class
   configuration is rigid in time).
3. **Tokens.** $\Sigma_t$ is drawn around $G_i(t)$, by default from a Wishart
   distribution of arithmetic mean $G_i(t)$,
   $\Sigma = G^{1/2} (X X^\top / \nu)\, G^{1/2}$ with $X \in \mathbb{R}^{p \times \nu}$
   standard Gaussian ($\nu$ = `df`), or the inverse Wishart.

`scenario` sets how the class is carried (`"static"`, `"rotating"`: only the
direction of rotation of $u_i(t)$ tells the class, `"per_position"`: a new class
plane at every step) and `target="continuous"` gives a regression target
$y \sim \mathcal{U}[-1, 1]$ with $u(t) = r\, y\, e_1(t)$. With `n_steps=1` the
generator draws plain covariance matrices around $G(0)$ (the rotating scenario
needs two steps).

```python
from spdnet_datasets.synthetic import SeriesConfig, generate_series, validate_series

series = generate_series(SeriesConfig(n_features=8, n_steps=16), n_series_per_class=100)
series.data.shape          # (300, 16, 8, 8)
validate_series(series)    # distances, dispersion, kappa quantiles, n/p, mask fraction
```

### Options

All options are off by default; with every option off the output does not
change. The corruptions (noise, conditioning, masking) are drawn from random
streams of their own, after the tokens: a token that is not corrupted is the
token of the uncorrupted dataset with the same seed.

`class_radius`
: $u_i = r(\cos a_i\, e_1 + \sin a_i\, e_2)$ ($r$ = `class_radius`, the
  same for every class), then centred, $u_i \leftarrow u_i - \frac{1}{N}\sum_j u_j$,
  so that $G(t)$ is the Karcher mean of the class centres. Classes that should
  differ in difficulty differ in dispersion instead (per-class `df`, `n_obs` or
  `tangent_noise_std`, below).

`class_layout="orthogonal"`
: $u_i = r\, e_i$ with $(v, e_1, \dots, e_N)$ orthonormal, then centred, so
  that $N \le d - 1$: $\|u_i - u_j\| = r\sqrt{2}$ for every pair, the classes
  are equidistant in the tangent space at $G(t)$ (in affine-invariant
  distance, up to curvature), and $\|u_i\| = r\sqrt{1 - 1/N}$. In the plane
  layout, $N \ge 4$ classes are not equidistant. The layout is meaningful for
  $p \ge 3$: for $p = 2$ ($d = 3$) at most two classes fit (more raise a
  `ValueError`), and two classes are equidistant in any layout, so that the
  orthogonal layout is then the plane layout up to a rotation, with distance
  $r\sqrt{2}$ instead of $2r$.

`trajectory="random_walk"`
: $G(t+1) = \operatorname{Exp}_{G(t)}(\delta\, w_t)$ with
  $\delta = L / (T-1)$, $w_0 = v$ and $w_t$ a new uniform unit direction in
  coordinates at $G(t)$: the step length is that of the geodesic, the
  direction changes. The class vectors are transported step by step,
  $u_i(t+1) = \Gamma_{G(t) \to G(t+1)}\, u_i(t)$ (on a curved space, transport
  depends on the path); they are orthogonal to the first step only.

`df`, `n_obs`, `tangent_noise_std` per class
: Each takes one value or a list of one value per class, $(\nu_1, \dots, \nu_N)$:
  the classes share their radius and differ in dispersion around their
  centres. `df` sets the Wishart degrees of freedom of class $i$ (a small
  $\nu_i$ spreads the tokens), `n_obs` the number of observations per token
  with `token_estimator`, and `tangent_noise_std` the std $\sigma_i$ of the
  per-step noise on the class vector, $u_i(t) \leftarrow u_i(t) + \sigma_i z_i(t)
  - \frac{1}{N}\sum_j \sigma_j z_j(t)$ with $z_i(t)$ standard Gaussian
  coordinates: the noise is centred over the classes, so that $G(t)$ stays the
  centre of the class centres, and the std of the noise of class $i$ is
  $\big(\sigma_i^2 (1 - \tfrac{2}{N}) + \tfrac{1}{N^2}\sum_j \sigma_j^2\big)^{1/2}$.
  A list of equal values gives the same output as the single value. Per-class
  lists are defined for class targets (`target="continuous"` takes single
  values); the rotating scenario accepts per-class `df` and `n_obs` but no
  tangent noise.

`token_estimator`, `n_obs`
: Each token is estimated from $n$ = `n_obs` Gaussian observations
  $x_k \sim \mathcal{N}(0, G_i(t))$ by an estimator of
  `spdnet_datasets.core.estimators` (`"scm"`, `"ledoit_wolf"`, ...), after
  removing their sample mean, as for real data (so $n \ge p + 1$); `df` is not
  used. The SCM is then a Wishart draw with $n - 1$ degrees of freedom scaled
  by $(n-1)/n$: what changes with respect to `df` is the explicit ratio $n/p$
  (1.5 to 5 on real series) and the shrinkage of Ledoit-Wolf, which lowers the
  condition number of the tokens. For Wishart draws, `df` plays the role of
  $n$ (`validate_series` reports `n_over_p` = `df / p`).

`noise_level`, `noise_fraction`
: A token drawn with probability `noise_fraction` becomes
  $\Sigma + \tfrac{\operatorname{tr}\Sigma}{p}\, N N^\top$, $N \in \mathbb{R}^{p \times p}$
  with $\mathcal{N}(0, \sigma^2/p)$ entries ($\sigma$ = `noise_level`), so
  that $\mathbb{E}[N N^\top] = \sigma^2 I$. The noise is relative: it is
  scaled by the mean eigenvalue $\operatorname{tr}\Sigma / p$ of the token it
  is added to, so that its size relative to the token, $\sigma^2$, does not
  depend on the scale of the token (an absolute $\sigma^2 I$ would drown the
  tokens of small scale and leave the others untouched). It lowers the
  condition number and moves the token away from $G_i(t)$. The level is
  common to all classes: it models a class-agnostic corruption, whereas
  per-class differences go through the dispersion options above.

`ill_conditioned_fraction`, `ill_conditioned_kappa`, `ill_conditioned_by`
: A token (or every token of a series, `ill_conditioned_by="series"`) drawn
  with probability `ill_conditioned_fraction` has its log-spectrum stretched
  around its mean $m = \frac{1}{p}\sum_k \log\lambda_k$:
  $\log\lambda_k' = m + \alpha(\log\lambda_k - m)$, with
  $\alpha = \log\kappa^\star / \log(\lambda_{\max}/\lambda_{\min})$, that is
  $\Sigma' = (\det\Sigma)^{(1-\alpha)/p}\, \Sigma^\alpha$. Its condition number
  becomes exactly $\kappa^\star$ (1e6 to 1e9, below the 1e12 limit of
  `check_spd`), while its eigenvectors, the order of its eigenvalues and its
  determinant are kept: the class signal stays readable in the orientation and
  the volume of the token, and in log-Euclidean coordinates the token is
  $\log\Sigma' = m I + \alpha(\log\Sigma - m I)$, an affine image of the clean
  one. Affine-invariant distances to the centres, on the other hand, grow
  with $\alpha$.

`mask_mode`, `mask_fraction`, `min_tokens`
: The number of masked tokens of a series is
  $K = \min(B, T - \texttt{min\_tokens})$ with
  $B \sim \operatorname{Binomial}(T, \texttt{mask\_fraction})$: at least
  `min_tokens` tokens remain, so that a series is never empty (with $T = 1$,
  nothing is masked). `"random"` masks $K$ positions drawn uniformly;
  `"truncate"` masks the last $K$ tokens, which gives variable-length series
  padded at the end. As in `CovarianceSeries` and `collate_series`, a masked
  token is the identity matrix and `SeriesData.mask` (`(n_series, T)`, bool) is
  `False` there. `validate_series` reports the masked fraction and leaves the
  masked tokens out of the dispersion and of the condition numbers.

The i.i.d. generators above (`WishartGenerator` in particular) and
`generate_series` both draw Wishart matrices, but they do not share code:
`WishartGenerator` uses scipy with one random scale matrix per class, without
time axis.
