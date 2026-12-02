# Synthetic data

`spdnet_datasets.synthetic` generates SPD datasets whose class differences
are known, to study what a network or a batch normalization can separate.

```{dataset-preview} synthetic
```

## Simulators

Each generative model is a class derived from `CovarianceSimulator`
(module `synthetic.simulators`):

```text
CovarianceSimulator (abstract)
├── WishartSimulator      i.i.d. covariances around class centres (T = 1)
├── SeriesSimulator       covariance series (SeriesConfig, generate_series)
└── AnisotropicSimulator  i.i.d. covariances, anisotropic tangent nuisance
```

| simulator | data | the class is carried by | typical use |
|---|---|---|---|
| `WishartSimulator` | $(n, p, p)$ | class centres (eigenvalue profiles or perturbations of a random SPD matrix); dispersion `df` per class | classification of covariances, Wishart vs. inverse Wishart, spectrum-only classes |
| `SeriesSimulator` | $(n, T, p, p)$ | tangent class vectors along a trajectory $G(t)$, static, rotating or per-position; or a continuous target | sequence models, masking, corruptions |
| `AnisotropicSimulator` | $(n, p, p)$ | a tangent offset in directions where the nuisance is weak | multivariate (tensor) batch normalization |

A simulator holds a configuration dataclass (`simulator.config`:
`WishartConfig`, `SeriesConfig`, `AnisotropicConfig`), built from keyword
arguments or passed whole. `sample(seed=None)` draws a dataset (the seed of
the configuration by default; the same seed gives the same data) and returns
a result with `data` (SPD matrices), `labels`, `mask` and `info`:
a `SimulationResult` for the i.i.d. simulators, the `SeriesData` of
`generate_series` for `SeriesSimulator`. `validate(result)` returns
diagnostics (smallest eigenvalue, condition numbers, distances to the
centres), and `config_dict()` the parameters as a JSON-serialisable
dictionary. `dtype` (float64 by default, also given by name, `"float32"`) is
the dtype of `data` (and of the `trajectory` and `centres` of a series): a
field of `WishartConfig` and `AnisotropicConfig`, an argument of
`SeriesSimulator` (`SeriesConfig` is unchanged). Everything is computed in
float64 and cast at the end, so that a float32 dataset is the float64 one
rounded. The samplers are the module-level functions of
`synthetic.series` (`sample_wishart`, `sample_isospectral`,
`spectral_centres`, `perturbed_centres`): the classes share one sampling
code path.

```python
from spdnet_datasets.synthetic import AnisotropicSimulator, WishartSimulator, create_dataloaders

simulator = WishartSimulator(n_features=16, n_classes=3, n_per_class=120,
                             class_centres="spectral", distribution="isospectral",
                             centre_options={"discriminant_position": "small"})
result = simulator.sample(seed=0)        # result.data (360, 16, 16), result.labels (360,)
simulator.validate(result)               # dispersion per class, kappa quantiles, ...
train, val, test, n_classes = create_dataloaders(result.data, result.labels, seed=0)

result = AnisotropicSimulator(n_features=6, n_per_class=[200, 100, 50]).sample()
```

(iid-datasets)=
## I.i.d. covariances: `WishartSimulator`

The samples of class $c$ are drawn around a centre $G_c$, with
`n_per_class` samples per class (one value or one per class).

**Class centres** (`class_centres`, parameters in `centre_options`):

`class_centres="spectral"` (`spectral_centres`)
: $G_c = \operatorname{diag}(\lambda^{(c)})$. `generate_eigenvalues` builds
  the profile: `max_value` and `conditioning` set the range
  $[\lambda_{\max} / \kappa, \lambda_{\max}]$, `mode` spaces the eigenvalues
  (`"geomspace"`, `"linspace"`, or `"constant"`: `n_discriminant` eigenvalues
  at the maximum, the others at the minimum), and `n_discriminant`
  eigenvalues, at the large end, the small end or both
  (`discriminant_position`), are multiplied by
  $(1 + \texttt{class\_separation\_ratio})^{c}$ for class $c$.

`class_centres="perturbed"` (`perturbed_centres`)
: $G_c = B + s\,\|B\|_F\, P_c / \|P_c\|_F + 10^{-6} I$, with
  $B$ = `random_SPD(p, conditioning)`, $P_c$ = `random_SPD(p, 5)` and
  $s$ = `perturbation_strength`; the seed of $B$ is `seed` (that of the
  configuration by default) and that of $P_c$ is `seed + c + 1000`.

**Samples** (`distribution`, with `df` one value or one per class):

`"wishart"`, `"inverse_wishart"`
: Wishart or inverse Wishart of arithmetic mean $G_c$ (`sample_wishart`,
  see [Covariance series](#series)):
  $\Sigma = G_c^{1/2} (X X^\top / \nu)\, G_c^{1/2}$ or
  $\Sigma = (\nu - p - 1)\, G_c^{1/2} (X X^\top)^{-1} G_c^{1/2}$, $\nu$ = `df`.

`"isospectral"`, `isospectral_blocks`
: $\Sigma = Q\, G_c\, Q^\top$ with $Q$ drawn per token from the Haar
  distribution on $O(p)$, or on the block-diagonal subgroup
  $\operatorname{diag}(Q_1, \dots, Q_k)$ with blocks of sizes
  `isospectral_blocks`. Every token has exactly the spectrum of its centre,
  so that the class can only be read from the eigenvalues; the arithmetic mean
  is $\tfrac{\operatorname{tr} G_c}{p} I$ (one block), not $G_c$. `df` is not
  used. It is also a token distribution of `SeriesConfig`, but its natural use is
  with spectral centres.

For an integer `n_per_class`, the draws are bit for bit those of the former
`generate_series(SeriesConfig(n_steps=1, class_centres=...))` with the same
seed: these options moved from `SeriesConfig` to `WishartSimulator`, which
keeps `SeriesConfig` to the series. `validate` reports the diagnostics of
`validate_series` with the affine-invariant mean of the centres as reference
point.

(series)=
## Covariance series: `SeriesSimulator`

`SeriesSimulator(SeriesConfig(...), n_series_per_class)` and the functions
it wraps, `generate_series` and `validate_series` (unchanged), draw labelled
series $(\Sigma_0, \dots, \Sigma_{T-1})$ for sequence models.
Geometry is affine-invariant; tangent vectors at $G$ are written in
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
   standard Gaussian ($\nu$ = `df`), that is $\mathcal{W}(G/\nu, \nu)$, or the
   inverse Wishart of the same mean,
   $\Sigma = (\nu - p - 1)\, G^{1/2} (X X^\top)^{-1} G^{1/2}$ ($\nu > p + 1$).
   Both are drawn by `sample_wishart`, the only Wishart sampler of the package.

`scenario` sets how the class is carried (`"static"`, `"rotating"`: only the
direction of rotation of $u_i(t)$ tells the class, `"per_position"`: a new class
plane at every step) and `target="continuous"` gives a regression target
$y \sim \mathcal{U}[-1, 1]$ with $u(t) = r\, y\, e_1(t)$. With `n_steps=1` the
generator draws plain covariance matrices around $G(0)$ (the rotating scenario
needs two steps).

```python
from spdnet_datasets.synthetic import SeriesConfig, SeriesSimulator, generate_series, validate_series

series = generate_series(SeriesConfig(n_features=8, n_steps=16), n_series_per_class=100)
series.data.shape          # (300, 16, 8, 8)
validate_series(series)    # distances, dispersion, kappa quantiles, n/p, mask fraction

simulator = SeriesSimulator(n_series_per_class=100, n_features=8, n_steps=16)
simulator.sample()         # the same SeriesData
```

### Series options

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

## Anisotropic nuisance: `AnisotropicSimulator`

**Why.** For Wishart samples, the whitened tangent vector
$\log(G^{-1/2} \Sigma G^{-1/2}) = \log(X X^\top/\nu)$ is close to isotropic:
in orthonormal coordinates (diagonal entries, $\sqrt{2}$ times the
off-diagonal ones) every direction has a std of about $\sqrt{2/\nu}$. A
scalar normalization of the dispersion (one variance for the whole tangent
space) then whitens the batch, and a batch norm that normalizes the full
tangent covariance has nothing more to correct. `AnisotropicSimulator`
builds the case where it has: a nuisance shared by all classes, $\alpha$
times stronger in `n_loud` directions than in the others, with the class
signal in the quiet directions. It is designed to test multivariate (tensor)
batch normalization.

**Model.** With $d = p(p+1)/2$, the tangent coordinates of a sample of class
$k$ are

$$
u = Q\,\big(\delta\, e_{n_\ell + k} - c + s \odot z\big), \qquad
z \sim \mathcal{N}(0, I_d), \qquad
s_j = \begin{cases} \sigma \alpha & j \le n_\ell \\ \sigma & j > n_\ell \end{cases}
$$

with $\delta$ = `separation`, $\sigma$ = `noise_std`, $\alpha$ =
`anisotropy`, $n_\ell$ = `n_loud` ($n_\ell + N \le d$ for $N$ classes),
$c = \frac{\delta}{N} \sum_k e_{n_\ell + k}$ the mean class offset when
`center_classes=True` (the class signals are then centred on $M$) and
$c = 0$ otherwise. $Q$ is a Haar rotation of $\mathbb{R}^d$ (`rotated=True`)
or the identity. With $S$ the symmetric matrix of coordinates $u$ and
$M$ = `random_SPD(p, conditioning)`,

$$
X = M^{1/2} \exp(S)\, M^{1/2} \quad (\texttt{geometry="ai"}), \qquad
X = \exp(\log M + S) \quad (\texttt{geometry="logeuc"}).
$$

The rotation $Q$ makes the loud directions oblique: they are not coordinate
axes, so that a per-coordinate (diagonal) variance does not whiten them,
only a full normalization of the tangent covariance does. The two mappings
place the same tangent vectors in the affine-invariant or the
log-Euclidean tangent space at $M$, so that neither geometry is favoured by
construction: $u$ is the whitened affine-invariant logarithm of $X$ at $M$
in the first case, its log-Euclidean logarithm in the second. They coincide
when $M$ is a multiple of the identity; otherwise they differ by curvature
terms, which matter when the loud std $\alpha\sigma$ is of order 1.

The draws, in this order, are $M$, $Q$ and $z$ (one torch generator seeded
with `seed`): a different `n_per_class` keeps $M$ and $Q$. The deterministic
part, from $(z, Q, M)$ to $X$, is `anisotropic_from_draws`; `info` holds
`centre` ($M$) and `rotation` ($Q$).

## Loaders and experiment grids

`SimulationDataset` and `create_dataloaders` of `synthetic.dataset` wrap
matrices (arrays, or the `data` and `labels` of an i.i.d. simulator) in a
PyTorch dataset and train / validation / test loaders;
`ExperimentConfig` and the grids of `synthetic.config` (`GRID_REGISTRY`,
`EXPERIMENT_SETS`, `get_configs_for_grid`) describe the parameter sweeps of
the batch normalization study.

### Former generators (deprecated)

The classes of `synthetic.data_generator` are thin wrappers of
`WishartSimulator`; they warn with a `DeprecationWarning`,
keep their signatures and `info` dictionaries, and draw from the same
distributions as before, though not the same numbers (their random streams
were numpy and scipy, they are now torch).

| former class | `WishartSimulator` |
|---|---|
| `ScaleMatrixGeneratorDiagonal` | `class_centres="spectral"`, `distribution="isospectral"` |
| `ScaleMatrixGeneratorBlock` | the same with `isospectral_blocks=[p // 2, p - p // 2]`, then $\Sigma \leftarrow R \Sigma R^\top$ with a Haar rotation $R$ drawn once per generator |
| `WishartGenerator` | `class_centres="perturbed"`, `distribution="wishart"` (`discriminant_position="large"`) or `"inverse_wishart"` (`"small"`), output times $\nu$ or divided by $\nu - p - 1$ |

The last column reflects the parametrisation: `WishartSimulator` draws
samples of arithmetic mean $G_c$, $\Sigma = G^{1/2} (X X^\top / \nu)\, G^{1/2}$ for
the Wishart, whereas `WishartGenerator` returned the draws of
`scipy.stats.wishart(df, scale)` and `invwishart(df, scale)`, of means
$\nu S$ and $S / (\nu - p - 1)$. `sample_wishart(..., parametrisation="scale")`
draws in that parametrisation, which `WishartGenerator` uses for the inverse
Wishart with $\nu \in \{p, p + 1\}$, whose mean does not exist.
`WishartGenerator._generate_scales` returns `perturbed_centres` bit for bit
and leaves the global torch seed as before. `generate_eigenvalues` and
`shuffle_data` stay importable from `synthetic.data_generator` without warning.
