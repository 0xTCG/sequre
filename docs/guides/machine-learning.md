# Machine learning

`sequre.stdlib.learn` trains and applies models on secure data: linear and logistic regression, neural networks,
linear SVM, PCA and multiple imputation. The regressions and the neural network take their tensor type as a
parameter, so the same code trains on plaintext arrays, on `Sharetensor`s and on `MPU`s.

## Linear regression

```python
from sequre.stdlib.learn.lin_reg import LinReg

model = LinReg(initial_w).fit(mpc, X=X, y=y, step=0.01, epochs=3)

coefficients = model.coef_.reveal(mpc)
predictions = model.predict(mpc, X)
```

`initial_w` has one row per feature plus one for the bias, and its type decides how the model trains: pass an
`MPU` to train on distributed data, a `Sharetensor` to train on shares. Training is by batch gradient descent
(`optimizer="bgd"`, the default) or mini-batches (`"mbgd"`). With fewer than three features, `fit` solves the normal
equations directly instead and ignores the initial weights, `step` and `epochs`.

`examples/linear_regression.codon` trains a plaintext and a secure model side by side;
[tutorial 3](../tutorials/distributed-data.md) walks through it.

## Logistic regression

```python
from sequre.stdlib.learn.log_reg import LogReg

model = LogReg(initial_w)                              # two classes
model = LogReg(initial_w, variant="multinomial")       # softmax over several classes

model.fit(mpc, X=X, y=y, step=0.1, epochs=10)
probabilities = model.predict(mpc, X)
```

`initial_w` has one row per feature plus the bias row, and one column per class.

## Neural networks

`Sequential` is a small Keras-style network of fully connected layers:

```python
from sequre.stdlib.learn.neural_net.layers import Input, Dense
from sequre.stdlib.learn.neural_net.model import Sequential

layers = (
    Input[type(X)](features),
    Dense[type(X)]("relu", 8, "normal", "zeros"),
    Dense[type(X)]("linear", 1, "normal", "zeros"))

model = Sequential(layers).compile(mpc, loss="hinge", optimizer="bgd")
model.fit(mpc, X=X, y=y, epochs=2, step=0.1, momentum=0.9, verbose=True)

loss = model.get_loss(mpc, X, y)
predictions = model.predict(mpc, X)
```

- A `Dense` layer takes its activation, its size, and the initializers of its weights and biases.
- **Activations:** `linear`, `relu`, `leaky_relu`, `hardtanh`, `relu6`, `asigmoid`, `sigmoid`, `tanh`, `exp`, `sin`,
  `cos`, `tan`, `cot`, `sinh`, `cosh`, `gelu`, `silu`, `erf`, and `softmax` as the output layer.
- **Losses:** `hinge`, `mse`, `binary_crossentropy`, `categorical_crossentropy`.
- **Optimizers:** `bgd`, or `mbgd` with a `batch_size` passed to `fit`. Both use Nesterov momentum.

`examples/credit_scoring.codon` trains this network on an `MPU`.

## The other models

| Model | Import from | Notes |
|---|---|---|
| Linear SVM | `sequre.stdlib.learn.lin_svm` | `lsvm_train`, `lsvm_predict`, `lsvm_score`. On `Sharetensor`s |
| PCA | `sequre.stdlib.learn.pca` | Randomized PCA for distributed data |
| Multiple imputation | `sequre.stdlib.learn.mi` | `Imputer`, `MI` with Rubin's rules, `MICE` |

The [machine learning reference](../api/learn.md) documents every class and parameter.

## Nonlinear methods in models

Activations such as sigmoid and tanh are [nonlinear functions](nonlinear-functions.md), and a model lets you choose
how they are evaluated:

- **`Dense(..., method="chebyshev")`** is the default: a degree-20 polynomial on the activation's interval.
  Pass `method="decor"` for the function itself, to fixed-point precision. On the default ring the two cost about
  the same; on the field Decor's sigmoid and tanh cost a few times more.
- **`LogReg`** picks for you. Two-class models use Decor on ring shares and Chebyshev elsewhere; multinomial models
  use Decor. Pass `method=` to fix one.

Pre-activations outside the interval are clipped by default (`activation_clip=True`). Size `activation_interval`
to the values your layers produce.

## What a model reveals

Training a regression or a network reveals nothing by itself. With `verbose=True`, `fit` reveals the training loss
so that you can watch it. The weights stay secret until you reveal `coef_` or a prediction.

The linear SVM is more open: `lsvm_score` reveals the weights and every record's loss.

## Comparing with a plaintext run

To check a secure model against a plaintext one, both must start from the same weights. Draw them from the stream
that all parties share, and rewind the stream before each model:

```python
mpc.randomness.reset_global_seed()
with mpc.randomness.global_stream():
    plain_model = Sequential(plain_layers).compile(mpc, loss="mse", optimizer="bgd")

mpc.randomness.reset_global_seed()
with mpc.randomness.global_stream():
    secure_model = Sequential(secure_layers).compile(mpc, loss="mse", optimizer="bgd")
```

Then compare as in [tutorial 2](../tutorials/one-algorithm-many-types.md), and reach for
[`@debug`](debugging.md) when the two disagree.

## Full pipelines

The `applications/` directory has complete analyses built from these models: genome-wide association, kinship,
drug-target interaction, genotype imputation, credit scoring and more. See
[Examples and applications](examples.md).
