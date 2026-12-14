# Secure Machine Learning

_Defined in `stdlib/sequre/stdlib/learn/`_

Sequre provides privacy-preserving implementations of standard machine learning models. Most models are generic over the tensor type `T`, so the same code runs on `Sharetensor`, `MPU`, and plain `ndarray`.

## Linear regression — `LinReg[T]`

_Defined in `stdlib/sequre/stdlib/learn/lin_reg.codon`_

Secure linear regression with bias, supporting batch gradient descent (`"bgd"`), mini-batch gradient descent (`"mbgd"`), and an exact closed-form solver when there are fewer than three features.

### Construction

```python
from sequre.stdlib.learn.lin_reg import LinReg

model = LinReg[MPU](mpc)                             # empty weights
model = LinReg(initial_weights, optimizer="bgd")      # with initial weights
```

### Methods

| Method | Signature | Description |
|---|---|---|
| `fit` | `fit(mpc, X, y, step, epochs, verbose=False)` | Train the model and return `self` |
| `predict` | `predict(mpc, X, noise_scale=0.0)` | Predict on `X` (optionally adding `noise_scale * N(0, 1)` for stochastic imputation in [MI](#multiple-imputation-mi); not a privacy mechanism) |
| `loss` | `loss(mpc, X, y)` | Compute MSE loss $\|y - X\beta\|^2$ |
| `randomize_weights` | `randomize_weights(mpc, distribution="uniform")` | Reinitialize weights (public randomness: CP1 draws weights for `Sharetensor` models) |
| `estimate_step` | `LinReg.estimate_step(train, test)` | Static: estimate learning rate from covariance |

### Attributes

| Attribute | Type | Description |
|---|---|---|
| `coef_` | `T` | Learned weight vector (bias row included) |
| `optimizer` | `str` | `"bgd"` or `"mbgd"` |

### Optimizers

| Optimizer | Behaviour |
|---|---|
| `"bgd"` | Batch gradient descent: precomputes $X^TX$ and $X^Ty$, then updates $w \leftarrow w + \eta(X^Ty - X^TXw)$ |
| `"mbgd"` | Mini-batch gradient descent: splits data into 10 batches with the same update rule per batch |
| Closed form | Used automatically for $< 3$ features regardless of `optimizer`: $w = (X^TX)^{-1}X^Ty$ (ignores initial weights, `step`, and `epochs`) |

## Logistic regression — `LogReg[T]`

_Defined in `stdlib/sequre/stdlib/learn/log_reg.codon`_

Secure logistic regression with a bias, trained by batch (`"bgd"`) or mini-batch (`"mbgd"`) gradient descent on cross-entropy loss. Train on secret `Sharetensor`s or plaintext (public `Sharetensor` operands in the matrix product are not supported).

### Construction

```python
from sequre.stdlib.learn.log_reg import LogReg

model = LogReg(initial_weights)                                        # binary: Decor on ring, Chebyshev on field
model = LogReg(initial_weights, method="decor")                        # binary: Decor sigmoid on (-10, 10)
model = LogReg(initial_weights, variant="multinomial")                 # softmax over classes with Decor exp
model = LogReg(initial_weights, variant="multinomial", fixed_shift_softmax=4.0)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `initial_weights` | `T` | — | `(features + 1) × classes` weights (bias row last) |
| `optimizer` | `str` | `"bgd"` | `"bgd"` or `"mbgd"` |
| `interval` | `tuple[float, float]` | `(0, 0)` | Activation interval (`(0, 0)` selects the variant default) |
| `variant` | `str` | `"binary"` | `"binary"`, `"multinomial"`, or `"heuristic-multinomial"` |
| `method` | `str` | `""` | `"chebyshev"`, `"decor"`, or `""` (variant default) |
| `degree` | `int` | `0` | Chebyshev degree (`0` uses the default, `20`) |
| `fixed_shift_softmax` | `float` | `-1.0` | If `>= 0`, shifts softmax by this public offset instead of each row's maximum (avoids comparisons) |

### Nonlinear method defaults (`method=""`)

Activations run through [`sequre.stdlib.nonlinear`](../guides/nonlinear-functions.md):

- **`"binary"`:** Selected per call via `method_for(X)` (and `interval_for(X)`):
    - Uses **Decor** on ring `Sharetensor`s when Decor admits the interval (always true for the default interval); this is 11% faster than Chebyshev and exact.
    - Uses **Chebyshev** on field `Sharetensor`s (~3.4× faster than Decor's field division), in plaintext, on multiparty types (staying in their native arithmetic), for Chebyshev-only intervals like `(-50, 10)`, or whenever a non-zero `degree` is passed.
- **`"multinomial"`:** Defaults to **Decor** (faster for softmax on both moduli: 4% on the field, 2.1× on the ring).
- **`"heuristic-multinomial"`:** Defaults to **Chebyshev**.

### Variants

| Variant | Activation | Default interval (Chebyshev / Decor) |
|---|---|---|
| `"binary"` | $\sigma(z)$, input clipped to interval | `(-50, 10)` / `(-10, 10)` at $F = 32$ |
| `"multinomial"` | Row-wise softmax of $\tilde{X}w$ | `(-20, 0]` / `(-16, 0]` |
| `"heuristic-multinomial"` | Shifted `exp` without normalization (kept for comparison) | `(-20, 0]` / `(-16, 0]` |

*(Multinomial variants evaluate `exp` on $(-W, 0]$ after subtracting each row's maximum (`shift="max"`) or the public `fixed_shift_softmax`, so row maxima must stay near the chosen shift; see `softmax` in [Nonlinear functions](../guides/nonlinear-functions.md).)*

### Methods

| Method | Signature | Description |
|---|---|---|
| `fit` | `fit(mpc, X, y, step, epochs, verbose=False)` | Train the model and return `self` |
| `predict` | `predict(mpc, X)` | Class probabilities (activation of $\tilde{X}w$) |
| `loss` | `loss(mpc, X, y)` | Cross-entropy loss with bias column (`clipped_log` accurate on `(1e-4, 1]`) |
| `method_for` | `method_for(X)` | Return the `"decor"` or `"chebyshev"` method that a call on `X` will use |
| `interval_for` | `interval_for(X)` | Return the interval that a call on `X` will use |
| `randomize_weights` | `randomize_weights(mpc, distribution="uniform")` | Reinitialize weights randomly |

### Attributes

| Attribute | Type | Description |
|---|---|---|
| `coef_` | `T` | Learned weights, `(features + 1) × classes` (bias row last) |
| `optimizer`, `variant`, `method`, `degree` | | Configuration as constructed |
| `interval` | `tuple[float, float]` | Stored interval (`(0, 0)` when `"binary"` picks per call via `interval_for`) |
| `fixed_shift_softmax` | `float` | Public softmax shift (`-1` uses row maximum) |

## Linear SVM

_Defined in `stdlib/sequre/stdlib/learn/lin_svm.codon`_

Secure linear support-vector machine with hinge loss, with both secure (MPC) and offline (plaintext) implementations.

### Secure functions

| Function | Signature | Description |
|---|---|---|
| `backprop` | `backprop(mpc, x, y, w, b, l2)` | Single-sample gradient computation |
| `lsvm_predict` | `lsvm_predict(mpc, X, w, b)` | Predict: $Xw - b$ |
| `lsvm_score` | `lsvm_score(mpc, X, Y, w, b, l2)` | Hinge loss + L2 regularization |
| `lsvm_train` | `lsvm_train(mpc, X, Y, eta, epochs, l2, mini_batch_size, optimizer)` | Full training loop |

### Optimizers

| Optimizer | Description |
|---|---|
| `"sgd"` | Stochastic gradient descent (single-sample updates) |
| `"bgd"` | Batch gradient descent (full-dataset gradient) |
| `"mbgd"` | Mini-batch gradient descent |

### Offline (plaintext) counterparts

`offline_backprop`, `offline_lsvm_predict`, `offline_lsvm_score`, `offline_lsvm_train`.

## Principal component analysis (PCA)

_Defined in `stdlib/sequre/stdlib/learn/pca.codon`_

Randomized PCA for secure distributed dimensionality reduction using sketch-and-solve.

### Helper classes

#### `RandomSketching`

| Method | Description |
|---|---|
| `iterative(mpc, data, miss, data_mean, top_k, oversampling)` | Build a sketch from incomplete data via random bucketing (buckets and signs drawn from the global stream) |
| `vectorized(mpc, data, sketch_size)` | Build a sketch via random matrix multiplication (matrix drawn from the global stream) |
| `generate_sketch_matrix(shape)` | Draw a `0`/`1` sketching matrix (each row scaled to sum to `1`; zero rows redrawn) |

*(Because `generate_sketch_matrix` draws from the live PRG stream, call it inside `mpc.randomness.global_stream()` at every party, including CP0, as `vectorized` and `random_pca_without_projection` do.)*

#### `PowersStep`

| Method | Description |
|---|---|
| `with_lazy_norm(mpc, sketch, data, miss, mean, std_inv, iters)` | Power iteration with lazy normalization (supports missing data) |
| `without_norm(mpc, sketch, data, iters)` | Power iteration without normalization |

### Top-level functions

| Function | Description |
|---|---|
| `random_pca_with_norm(mpc, data, miss, mean, std_inv, top_k, oversampling, power_iters, filtered_size)` | Full PCA pipeline with normalization and missing-data handling |
| `random_pca_without_norm(mpc, data, mean, top_k, oversampling, power_iters)` | PCA without normalization; uses `via_mpc` for eigendecomposition |
| `random_pca_without_projection(mpc, data_mpp, top_k, oversampling, power_iters)` | Distributed PCA on `MPP` data (Algorithm 1 from [arXiv:2304.00129](https://arxiv.org/abs/2304.00129)) with QR via `via_mpc` |

## Multiple imputation (MI)

_Defined in `stdlib/sequre/stdlib/learn/mi.codon`_

Secure multiple imputation for missing data using Rubin's combining rules.

### `Imputer[M]`

Wraps any regression model `M` (such as `LinReg`) to handle train/test splitting and missing-value imputation.

| Method | Description |
|---|---|
| `Imputer(model)` | Wrap a regression model |
| `fit(mpc, complete_data, labels, step, epochs, mode)` | Train the underlying model on complete cases |
| `impute(mpc, data, miss_rows, miss_col, step, epochs, noise_scale)` | Split, train, and impute missing values |
| `impute_inplace(mpc, data, mask, miss_col, noise_scale)` | Impute missing values in place using a boolean mask |

Static helpers:

| Method | Description |
|---|---|
| `Imputer.count_missing_data(data, target_col, miss_val)` | Count missing entries in a column |
| `Imputer.split_train_test(data, target_col, ...)` | Split into complete and incomplete rows (`ndarray` and `MPU`) |

### `MI[IM, FM]`

Multiple imputation with Rubin's combining rules, using imputation model `IM` and final analysis model `FM`.

| Method | Description |
|---|---|
| `MI(factor, impute_model, fit_model)` | Configure `MI` with `factor` imputations |
| `fit(mpc, data, labels, miss_rows, miss_col, ...)` | Impute `factor` times, fit `FM` on each, and combine via Rubin's rules (`dump_imputed_data` is a debug option that reveals every imputed dataset) |
| `MI.rubin(mpc, weights)` | Static: combine weight estimates using Rubin's rules |

**Partitioned `MPU` imputation:** On `MPU` data in `"partition"` mode, each compute party receives only its own imputed values via `reveal_local` (once per imputation) and writes them into its local plaintext partition. No other party learns those rows, and communication scales with the number of missing rows (the owner learns the imputation model's noisy predictions for its rows).

### Imputation modes

| Mode | Constant | Description |
|---|---|---|
| Batched | `MI_BATCHED_MODE` | Train imputer once; generate `factor` imputations with noise |
| Stochastic | `MI_STOCHASTIC_MODE` | Retrain imputer with fresh random weights for each imputation |

### `MICE[IM, FM]`

Multiple Imputation by Chained Equations extends `MI` to iteratively impute multiple columns with missing values conditioned on the remaining columns.

## Neural networks — `Sequential[L]`

_Defined in `stdlib/sequre/stdlib/learn/neural_net/model.codon`_

A Keras-style sequential neural network supporting batch and mini-batch gradient descent with Nesterov accelerated momentum.

### Construction

```python
from sequre.stdlib.learn.neural_net.model import Sequential
from sequre.stdlib.learn.neural_net.layers import Input, Dense
from sequre.types.multiparty_union import MPU

layers = (
    Input[MPU](16),
    Dense[MPU]("relu", 32, "normal", "zeros"),
    Dense[MPU]("linear", 1, "normal", "zeros"))

model = Sequential(layers).compile(mpc, loss="hinge", optimizer="bgd")
```

### Methods

| Method | Signature | Description |
|---|---|---|
| `compile` | `compile(mpc, loss, optimizer, *args, **kwargs)` | Initialize layer weights and configure loss/optimizer; returns `self` |
| `fit` | `fit(mpc, X, y, step, epochs, momentum, batch_size=0, verbose=False)` | Train the model (`batch_size` required when `optimizer="mbgd"`) |
| `predict` | `predict(mpc, X)` | Run forward pass and return the final layer's output |
| `get_loss` | `get_loss(mpc, X, y)` | Run forward pass and compute loss |

### Optimizers

| Optimizer | Description |
|---|---|
| `"bgd"` | Batch gradient descent (full-dataset gradient per epoch) |
| `"mbgd"` | Mini-batch gradient descent (batches of `batch_size`) |

### `compile`

```python
model = Sequential(layers).compile(mpc, loss="binary_crossentropy", optimizer="bgd", loss_interval=(1e-4, 1.0))
```

- **`loss_interval`:** Interval for the cross-entropy logarithm (predictions are clipped into it; lower bound must be $\ge 10^{-4}$).
- **Fused output gradients:** `sigmoid` + `"binary_crossentropy"` and `softmax` + `"categorical_crossentropy"` backpropagate the exact fused gradient $\hat{y} - y$ with no division (`softmax` expects row labels summing to `1`, one-hot or soft).
- **`softmax` restriction:** Because `softmax` has no element-wise derivative, it is only allowed as the output layer with `"categorical_crossentropy"`.
- **Disclosures:** Nothing is revealed during training unless `verbose=True`, which reveals the training loss summed over records (and over output columns on `Sharetensor`s; per output column on multiparty types).

### Layers

_Defined in `stdlib/sequre/stdlib/learn/neural_net/layers.codon`_

#### `Input[ctype]`

Input layer carrying no trainable parameters:

```python
Input[type(X)](size)
```

#### `Dense[ctype]`

Fully connected layer computing $f(s \cdot (xW + b))$ and updated with Nesterov momentum:

```python
Dense[type(X)](activation, size, kernel_initializer="uniform", bias_initializer="uniform",
               kernel_interval=(0.0, 1.0), kernel_scale=1.0, pre_act_scale=1.0, method="chebyshev",
               activation_interval=(0.0, 0.0), activation_degree=0, activation_clip=True,
               activation_reduction=False)
```

| Parameter | Default | Description |
|---|---|---|
| `activation` | — | One of the [activations](#activations) below |
| `size` | — | Number of neurons |
| `kernel_initializer`, `bias_initializer` | `"uniform"` | `"uniform"`, `"normal"`, `"zeros"`, or `"ones"` |
| `kernel_interval`, `kernel_scale` | `(0, 1)`, `1` | Map initializer draws onto `kernel_interval` and scale by `kernel_scale` locally (e.g., SIREN's $U(-\sqrt{6/n}/\omega, \sqrt{6/n}/\omega)$) |
| `pre_act_scale` | `1` | Pre-activation multiplier $s$ (SIREN's $\omega$), propagated through the backward pass |
| `method` | `"chebyshev"` | `"chebyshev"` (default) or `"decor"` |
| `activation_interval` | `(0, 0)` | Activation interval (`(0, 0)` uses method default) |
| `activation_degree` | `0` | Chebyshev degree (`0` uses default) |
| `activation_clip` | `True` | Clip pre-activations to interval (ignored for Decor's periodic `sin`, `cos`, `tan`, `cot`) |
| `activation_reduction` | `False` | Chebyshev `sin`/`cos` only: reduce inputs mod $2\pi$ first onto $(-\pi, (2n_{cp} + 1)\pi)$ |

**Layer notes:**

- **`activation_reduction` support:** Only supports `Sharetensor` on ring shares and `ndarray`. Other layer types raise `ValueError` at construction; field shares raise at `compile` before any communication.
- **Clipped backward derivatives:** During training, `Sharetensor` and `ndarray` layers use the clipped function's derivative outside the interval (`0` for saturating activations, $0.5(1 + t)$ for `gelu`, and $s$ for `silu`). Other layer types evaluate $f'$ at the clipped point (where `gelu`'s inner derivative grows as $\lvert x \rvert^3$ outside the inner interval).
- **Decor vs. Chebyshev in `Dense`:**
    - On `Sharetensor` layers, Decor `sin` and `cos` fold `pre_act_scale` into Decor's scaling, and `sin` reuses `cos` from the same opening.
    - With the default `"chebyshev"` method, `sin`, `cos`, `tan`, and `cot` saturate outside `(-π, π)`, `(-π, π)`, `(-1.2, 1.2)`, and `(0.4, 2.7)`. Size `activation_interval` accordingly or pass `method="decor"`.
    - On the field, Decor's dividing activations (`sigmoid`, `tanh`, `tan`, `cot`, `silu`, `gelu`) cost several times more than Chebyshev. On the ring, Decor costs ~10% more than degree-20 Chebyshev (whose error is $\approx 2 \times 10^{-3}$ for `sigmoid` and $4 \times 10^{-3}$ for `tanh`, vs. $\approx 4 \times 10^{-6}$ for Decor) and is cheaper than a Chebyshev interpolant of equal accuracy.

### Activations

_Defined in `stdlib/sequre/stdlib/learn/neural_net/activations.codon`_

Each activation provides `f(mpc, x, method="chebyshev", interval, degree, clip)`, `df(...)`, and `f_with_derivative(...)` (which shares work between forward and backward values where possible). `activate`, `dactivate`, and `activate_with_derivative` dispatch by runtime name.

*(Note: Neural-net activations default to `"chebyshev"`, whereas `sequre.stdlib.nonlinear` defaults to `"decor"` / `"auto"`.)*

| Activation | Function | Evaluation |
|---|---|---|
| `"linear"` | $x$ | Identity |
| `"relu"`, `"leaky_relu"` | $\max(0, x)$; $x$ if $x > 0$ else $0.01x$ | Comparisons |
| `"hardtanh"`, `"relu6"` | $\min(\max(x, -1), 1)$; $\min(\max(x, 0), 6)$ | Comparisons (1 call for both masks) |
| `"asigmoid"` | $x / \sqrt{x^2 + 1}$ | Square root + division |
| `"sigmoid"`, `"tanh"`, `"exp"` | — | `method` (Decor or Chebyshev) |
| `"sin"`, `"cos"`, `"tan"`, `"cot"` | Radians | `method` (Decor accepts any $x$) |
| `"sinh"`, `"cosh"` | — | `method` |
| `"gelu"` | $\frac{x}{2}\left(1 + \tanh\left(\sqrt{2/\pi}\,(x + 0.044715x^3)\right)\right)$ | Composed via `method` |
| `"silu"` | $x\,\sigma(x)$ | Composed via `method` |
| `"softmax"` | Row-wise softmax | Decor division + `exp` via `method` (output layer with categorical cross-entropy only) |
| `"erf"` | — | Chebyshev under either method; derivative's `exp` uses `method` |

### Losses

_Defined in `stdlib/sequre/stdlib/learn/neural_net/loss.codon`_

Each loss is averaged across records:

| Loss | Function | Derivative |
|---|---|---|
| `"hinge"` | $\max(0, 1 - y\hat{y})$ | $-y \cdot \mathbf{1}[1 - y\hat{y} > 0]$ |
| `"mse"` | $(y - \hat{y})^2 / 2$ | $\hat{y} - y$ |
| `"binary_crossentropy"` | $-(y \log \hat{y} + (1 - y)\log(1 - \hat{y}))$ | $(\hat{y} - y) / (\hat{y}(1 - \hat{y}))$, or $\hat{y} - y$ fused with `sigmoid` |
| `"categorical_crossentropy"` | $-\sum y \log \hat{y}$ | $-y / \hat{y}$, or $\hat{y} - y$ fused with `softmax` |

Cross-entropies clip $\hat{y}$ into `loss_interval` and compute `clipped_log` (a Chebyshev interpolant refined with Newton's method via Decor's `exp`).

### Examples

#### Credit score classification — [applications/credit_score.codon](https://github.com/0xTCG/sequre/blob/develop/applications/credit_score.codon)

Binary credit-score prediction with a single hidden layer trained on secret-shared data:

```python
from sequre.stdlib.learn.neural_net.layers import Input, Dense
from sequre.stdlib.learn.neural_net.model import Sequential

layers = (
    Input[type(X)](X.shape[1]),
    Dense[type(X)]("relu", 32, "normal", "zeros"),
    Dense[type(X)]("linear", 1, "normal", "zeros"))

model = Sequential(layers).compile(mpc, loss="hinge", optimizer="bgd")
model.fit(mpc, X=X, y=y, epochs=epochs, step=step_size, momentum=momentum, verbose=verbose)

prediction = model.predict(mpc, X)
```

#### Drug-target interaction — [applications/dti.codon](https://github.com/0xTCG/sequre/blob/develop/applications/dti.codon)

DTI inference with a 128-neuron hidden layer over 8,192 features:

```python
layers = (
    Input[type(X)](8192),
    Dense[type(X)]("relu", 128, "normal", "zeros"),
    Dense[type(X)]("linear", 1, "normal", "zeros"))

model = Sequential(layers).compile(mpc, loss="hinge", optimizer="bgd")
model.fit(mpc, X=X, y=y, step=0.2, epochs=50, momentum=0.9, batch_size=16)
```

#### SIREN — [applications/siren.codon](https://github.com/0xTCG/sequre/blob/develop/applications/siren.codon)

Implicit neural representation with two sine layers and a linear output fitting pixel coordinates to values. `siren_model` supports `ndarray` and `Sharetensor` (training `Sequential` on `MPU` layers has an open defect) using SIREN initialization and `pre_act_scale = omega`:

```python
from applications.siren import synthetic_image, siren_model

X, y = synthetic_image(8)                     # coordinates in [-1, 1]^2, pixels in [-1, 1]
mX, my = Sharetensor.enc(mpc, X), Sharetensor.enc(mpc, y)
with mpc.randomness.global_stream():          # every party draws the same initial weights
    model = siren_model(mpc, type(mX), 2, 16, 30.0)             # Decor's sin
model.fit(mpc, X=mX, y=my, step=0.01, epochs=4, momentum=0.9)
```

- **Training:** `step = 0.01` with `momentum = 0.9` consistently fits an 8 × 8 image below $10^{-4}$ within 100 epochs (whereas `0.03` can stall).
- **Method selection:** Because `pre_act_scale = 30` stretches the interval to roughly `(-90, 90)`, degree-20 Chebyshev errs by ~2. With `method="chebyshev"` and `degree=0`, `siren_model` picks the smallest multiple of 10 within `SIREN_SIN_TOLERANCE` ($10^{-6}$, degree `120` on `(-90, 90)`), or degree `30` with `reduce_interval=True` on ring shares (up to 4 compute parties; field shares raise `ValueError` at build time).

#### GWAS by logistic association — [applications/gwas_logreg.codon](https://github.com/0xTCG/sequre/blob/develop/applications/gwas_logreg.codon)

Fits one binary logistic regression per SNP on the SNP, covariates, and bias, returning each SNP's log odds ratio and classification accuracy (only those aggregates are revealed):

```python
from applications.gwas_logreg import load_gwas_data, gwas_logreg

geno, pheno, cov = load_gwas_data("geno.txt", "pheno.txt", "cov.txt", standardize_covariates=True)
w0 = array([[0.0] for _ in range(cov.shape[1] + 2)])  # SNP, covariates, and bias weights
betas, accuracies = gwas_logreg(mpc, Sharetensor.enc(mpc, geno), Sharetensor.enc(mpc, pheno),
                                Sharetensor.enc(mpc, cov), Sharetensor.enc(mpc, w0))
```

- Genotypes must be `0`, `1`, or `2` (missing values raise `ValueError`), and `standardize_covariates=True` normalizes features for the per-individual `step` (default `1.0`).
- Runs 50 epochs per SNP on `(-10, 10)`, defaulting to `LogReg`'s binary method (`"decor"` on ring shares, `"chebyshev"` on field shares; pass `method=` to override).
