# Down the stack

Sequre programs are usually written at the top level using `@sequre` functions and tensor expressions. When you need lower-level control—for example, running a specific subroutine in MPC instead of HE, choosing a matmul strategy, or calling raw CKKS routines—you can drop down the stack.

This page traces two examples from high-level code through all five layers. For the layer diagram, see [Architecture](../security/architecture.md#the-stack).

## Example A: PCA and `via_mpc`

### Starting point: high-level PCA

In [stdlib/sequre/stdlib/learn/pca.codon](https://github.com/0xTCG/sequre/blob/develop/stdlib/sequre/stdlib/learn/pca.codon), randomized PCA is written using standard tensor operators (`@` for matrix multiply, `.T` for transpose, and slicing).

Two steps cannot run efficiently in pure HE: orthonormalization and eigendecomposition. PCA drops into MPC for those steps using `via_mpc`:

```python
# Inside random_pca_without_projection:
# Step 4: orthonormalize requires comparisons, which HE cannot evaluate natively.
r_mpp = (p_mpa @ data_mpp.T).via_mpc(
    lambda stensor: orthonormalize(mpc, stensor))

# Step 6: eigendecomposition also runs in MPC.
u_mpa = z_cov_mpa.via_mpc(
    lambda stensor: eigen_decomp(mpc, stensor)[0][:top_components_count])
```

Calling `.via_mpc(fn)` on an encrypted `MPA` or `MPP` executes three steps:

1. Collectively decrypts encrypted data into additive shares (`E2S`).
2. Runs the lambda on the resulting `Sharetensor` using Beaver-triple MPC.
3. Re-encrypts the result back into the original distributed type (`S2E`).

Everything outside `via_mpc` (the `@` products and slicing) stays in HE.

### One layer down: type conversions

`E2S` and `S2E` are implemented in [stdlib/sequre/types/internal.codon](https://github.com/0xTCG/sequre/blob/develop/stdlib/sequre/types/internal.codon):

- `Ciphertensor.to_sharetensor(mpc, ...)`: decrypts via `E2S`.
- `Sharetensor.to_ciphertensor(mpc, ...)`: re-encrypts via `S2E`.
- `to_mpp`, `to_mpa`, `to_mpu`: handle the multiparty wrappers.

These delegate to `mpc.mhe.ciphervector_to_additive_share_vector` and `mpc.mhe.additive_share_vector_to_ciphervector` in [stdlib/sequre/mpc/mhe.codon](https://github.com/0xTCG/sequre/blob/develop/stdlib/sequre/mpc/mhe.codon), documented in [Shechi runtime](shechi-runtime.md).

### The deepest layer: Lattiseq protocols

Those MHE conversion methods call Lattiseq's distributed CKKS protocols (`E2SProtocol`, `S2EProtocol`, `RefreshProtocol`), which operate directly on ring polynomials, NTT transforms, and secret-key shares. See [Lattiseq](lattiseq.md) and [CKKS operations](ckks-operations.md).

You rarely need to touch this layer unless implementing new collective protocols or debugging bootstrap precision.

## Example B: how `@` picks a matmul strategy

### Starting point: linear regression

In [stdlib/sequre/stdlib/learn/lin_reg.codon](https://github.com/0xTCG/sequre/blob/develop/stdlib/sequre/stdlib/learn/lin_reg.codon), the gradient descent loop evaluates:

```python
cov = X_tilde.T @ X_tilde  # n x n
ref = X_tilde.T @ y         # n x 1
```

When `X_tilde` is a `Sharetensor`, `@` runs Beaver-triple matmul. When `X_tilde` is backed by a `Ciphertensor` (HE), `@` selects a strategy dynamically.

### One layer down: the cost selector

When a row-wise `Ciphertensor` is multiplied by a plaintext `ndarray`, `_switch_matmul_by_cost` in `ciphertensor.codon` estimates the cost of each eligible kernel from operand shapes (column-packed, row-packed, two diagonal-packed kernels, and, inside `mpc.allow_mpc_switch()`, switching through MPC) and executes the cheapest.

Because the cost model uses only public shapes and flags, every party (including CP0) selects the exact same route. See [Ciphertensor internals](ciphertensor-internals.md#matrix-products) for the cost model.

### Going deeper

The M1/M2/M3 kernels call `mpc.mhe.iadd`, `mpc.mhe.imul`, and `mpc.mhe.irotate` directly on ciphertexts (documented in [Shechi runtime](shechi-runtime.md)), which in turn call Lattiseq's `Evaluator` for CKKS polynomial arithmetic.

## When to drop a layer

Keep protocol code at the top level whenever possible:

- **Stay at `@sequre` / tensor level** for algorithm logic using built-in secure functions (`inv`, `sqrt`, `maximum`, etc.) and type-generic patterns. See [One algorithm, many secure types](../tutorials/one-algorithm-many-types.md).
- **Use `via_mpc` explicitly** for comparison-heavy or non-linear steps inside an otherwise HE pipeline (such as PCA eigendecomposition). See [MPC and MHE switching](../guides/switching.md).
- **Drop into `Ciphertensor` / MHE** when you need explicit control over ciphertext layouts, levels, or the matmul cost model. See [Ciphertensor internals](ciphertensor-internals.md) and [Shechi runtime](shechi-runtime.md).
- **Use Lattiseq directly** only when extending cryptographic protocols or debugging low-level noise/precision issues. See [Lattiseq](lattiseq.md) and [Lattiseq API](../api/lattiseq.md).

## Next steps

- [One algorithm, many secure types](../tutorials/one-algorithm-many-types.md): running the same code on `ndarray`, `Sharetensor`, and `MPU`.
- [Distributed data with Shechi](../tutorials/distributed-data.md): using Shechi's encrypted types.
- [Secure types](../guides/secure-types.md): `MPU`/`MPP`/`MPA` guide.
