# MPC and MHE switching

Shechi can move a value from encryption to secret shares and back in the middle of a computation. A program gets
the cheap linear algebra of homomorphic encryption and the comparisons, divisions and decompositions of MPC, each
where it is strongest.

## Why switch

Under encryption, additions and products run locally at each party, and one ciphertext packs thousands of numbers. However, encryption cannot compare two values, and deep or numerically sensitive routines such as matrix inversion or eigendecomposition are impractical in CKKS. Secret shares handle those operations well. A switch converts encrypted values to shares, runs the step in MPC, and converts the result back.

```mermaid
flowchart LR
    A["Ciphertexts<br/>at each party"] -->|"encryption to shares"| B["Shares"]
    B -->|"the step, in MPC"| C["Shares<br/>of the result"]
    C -->|"shares to encryption"| D["Ciphertexts<br/>of the result"]
```

## Explicit switching: `via_mpc`

Every Shechi type has `via_mpc`. Give it a function of a `Sharetensor`:

```python
result = mpu.via_mpc(lambda shares: some_function(mpc, shares))
result = mpp.via_mpc(lambda shares: some_function(mpc, shares))
result = mpa.via_mpc(lambda shares: some_function(mpc, shares))
result = ct.via_mpc(mpc, lambda shares: some_function(mpc, shares), S=Tuple[int, int])   # a Ciphertensor: mpc first, and the result's shape type
```

The result has the type you started from. Sequre's PCA uses this for its two steps that need MPC, inside an
otherwise encrypted computation:

```python
# orthonormalization needs comparisons
r = (p @ data.T).via_mpc(lambda shares: orthonormalize(mpc, shares))

# so does the eigendecomposition
u = z_cov.via_mpc(lambda shares: eigen_decomp(mpc, shares)[0][:top_components_count])
```

A `Sharetensor` has `via_mpc` too; it just calls the function. Code written with `via_mpc` therefore runs on every
secure type.

## Automatic switching

You do not need `via_mpc` for these. They switch when the data is encrypted, and you write them as usual:

| You write | What happens on encrypted data |
|---|---|
| `x > c`, `x < c` for a public number `c` | The comparison runs in MPC |
| `inv(mpc, x)` from `sequre.stdlib.builtin` | The inverse of a small matrix (up to 3 × 3) runs in MPC |
| `sigmoid(mpc, x)` and the other [nonlinear functions](nonlinear-functions.md) | Evaluated in MPC by Decor. The Chebyshev method, the default of log and erf, stays under encryption |
| `X @ Y` for two partition-mode tensors | Goes through MPC when the product crosses the parties' partitions |

Nothing switches while every compute party still holds its partition of an `MPU` in the clear: each party then
does the comparison, or evaluates the nonlinear function, on its own rows.

## Cost-based switching

For the product of an encrypted matrix and a plaintext one, switching is sometimes cheaper than any encrypted
kernel, and sometimes not. Inside `mpc.allow_mpc_switch()` Sequre estimates the cost of each option from the shapes
and takes the cheapest:

```python
with mpc.allow_mpc_switch():
    result = encrypted @ plain_matrix
```

Outside the block the product never leaves encryption. The estimate uses public information only, so every party
arrives at the same choice. [Ciphertensor internals](../developers/ciphertensor-internals.md#matrix-products) lists
the kernels and how they are costed.

## Every party makes the call

A switch involves the dealer, which supplies the random values MPC needs. So every operation that may switch,
which includes comparisons and every product under `allow_mpc_switch()`, must be called at every party, CP0
included. This is the same rule as everywhere in Sequre; here breaking it leaves the other parties waiting for
messages that never come.

## What a switch costs

Each switch is a collective decryption into shares and, on the way back, a collective encryption. For small
tensors that overhead can exceed what the switch saves. The statistics count switches, per ciphertext:

```python
print(mpc.stats.secure_mhe_mpc_switch_count)    # encryption to shares
print(mpc.stats.secure_mpc_mhe_switch_count)    # shares to encryption
```

Wrap a block in [`mpc.stats_log`](performance.md#measure-first) to see the counts for that block.

One more thing to know: values that come out of a switch are fixed point, whatever they were before. Integers must
therefore fit the fixed-point range, below $2^{31}$ in magnitude by default.

## When to switch

| Situation | What to do |
|---|---|
| Comparisons, nonlinear functions | Nothing: they switch on their own |
| The inverse of a small matrix | Call `inv` |
| A numeric routine of your own that needs comparisons or divisions | Wrap it in `via_mpc` |
| An encrypted matrix times a plaintext one | `with mpc.allow_mpc_switch():` |
| Only additions, products and rotations | Stay encrypted |

## How it works

The two conversions are multiparty protocols of their own: *encryption to shares* and *shares to encryption*.
[Shechi runtime](../developers/shechi-runtime.md#switching-between-encryption-and-shares) describes them, and
[Parameters and guarantees](../security/parameters.md#noise-and-masks-in-the-mhe-protocols) states what they hide.
