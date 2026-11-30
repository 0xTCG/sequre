# Down the stack

Sequre is usually written at the top level — `@sequre` functions and tensor expressions. However, it also allows for a finer control: maybe a particular subroutine is better in MPC than HE, specific matmul strategy needs to be picked, or even the raw CKKS procedures invoked.

This page traces two real examples from high-level code down through the layers, showing where each boundary is and when it makes sense to cross it.

For the layers themselves, see [Architecture](../security/architecture.md#the-stack).

## Example A: PCA and `via_mpc`

### Starting point: high-level PCA

In [stdlib/sequre/stdlib/learn/pca.codon](https://github.com/0xTCG/sequre/blob/develop/stdlib/sequre/stdlib/learn/pca.codon), the randomized PCA routines are written as straightforward linear algebra — matrix products, orthonormalization, eigendecomposition. Most of the algorithm stays at the top level: `@` for matrix multiply, `.T` for transpose, slicing for submatrix extraction.

But two operations can't be done (or are very expensive) in pure HE: orthonormalization and eigendecomposition. So PCA drops into MPC for those, using `via_mpc`:

```python
# Inside random_pca_without_projection:
# Step 4 — orthonormalize needs comparisons, which HE can't do natively.
r_mpp = (p_mpa @ data_mpp.T).via_mpc(
    lambda stensor: orthonormalize(mpc, stensor))

# Step 6 — eigendecomposition also needs MPC.
u_mpa = z_cov_mpa.via_mpc(
    lambda stensor: eigen_decomp(mpc, stensor)[0][:top_components_count])
```

What happens when `.via_mpc(fn)` is called on an encrypted type like `MPA` or `MPP`:

1. The encrypted data is collectively decrypted into additive shares (E2S protocol).
2. The lambda runs on the resulting `Sharetensor` — using Beaver-triple MPC.
3. The result is re-encrypted back into the original form (S2E protocol).

So `via_mpc` is the boundary between "stay in HE" and "temporarily drop into MPC for this one operation." Everything around it — the `@` products, the slicing — stays in the HE world.

### One layer down: type conversions

The E2S and S2E steps are implemented in [stdlib/sequre/types/internal.codon](https://github.com/0xTCG/sequre/blob/develop/stdlib/sequre/types/internal.codon):

- `Ciphertensor.to_sharetensor(mpc, ...)` — decrypts via the E2S protocol.
- `Sharetensor.to_ciphertensor(mpc, ...)` — re-encrypts via S2E.
- `to_mpp`, `to_mpa`, `to_mpu` — handle the multiparty wrappers.

These methods delegate to `mpc.mhe.ciphervector_to_additive_share_vector` and `mpc.mhe.additive_share_vector_to_ciphervector` — the core MHE conversion routines in [stdlib/sequre/mpc/mhe.codon](https://github.com/0xTCG/sequre/blob/develop/stdlib/sequre/mpc/mhe.codon), documented in [Shechi runtime](shechi-runtime.md).

### The deepest layer: Lattiseq protocols

Those MHE conversion methods ultimately call into the Lattiseq distributed CKKS protocols — `E2SProtocol`, `S2EProtocol`, `RefreshProtocol` — which operate on ring polynomials, NTT transforms, and secret key shards. For details, see [Lattiseq](lattiseq.md) and [CKKS operations](ckks-operations.md).

This layer rarely needs to be touched directly. But when implementing a new collective protocol or debugging bootstrap failures, this is where things end up.

## Example B: how `@` picks a matmul strategy

### Starting point: linear regression

In [stdlib/sequre/stdlib/learn/lin_reg.codon](https://github.com/0xTCG/sequre/blob/develop/stdlib/sequre/stdlib/learn/lin_reg.codon), the gradient descent loop does:

```python
cov = X_tilde.T @ X_tilde  # n x n
ref = X_tilde.T @ y         # n x 1
```

When `X_tilde` is a `Sharetensor`, this is a standard Beaver-triple matmul — one implementation, done. But when `X_tilde` is backed by a `Ciphertensor` (HE), the `@` operator has to make a choice.

### One layer down: the cost selector

When a row-wise `Ciphertensor` is multiplied by a plaintext `ndarray`, `_switch_matmul_by_cost` in
`ciphertensor.codon` estimates the cost of every kernel from the operands' shapes: column-packed, row-packed, two
diagonal-packed ones and, inside `mpc.allow_mpc_switch()`, the trip through MPC. It runs the cheapest.

So the same `@` in the algorithm can become a completely different computation, depending on the shapes. Every
party arrives at the same route, the dealer included, because the costs depend on public data only.
[Ciphertensor internals](ciphertensor-internals.md#matrix-products) shows the selector and its cost model.

### Going deeper

The M1/M2/M3 implementations call `mpc.mhe.iadd`, `mpc.mhe.imul`, `mpc.mhe.irotate` — working directly with ciphertext-level operations. These are the runtime's primitives, documented in [Shechi runtime](shechi-runtime.md). Below that, each of those methods calls into Lattiseq's `Evaluator` for the actual CKKS polynomial arithmetic.

## When to drop a layer

Most protocol code should stay at the top level. Here's a rough guide for when it makes sense to go deeper:

**Stay at `@sequre` / tensor level** for algorithm logic — this is where all the built-in secure functions (`inv`, `sqrt`, `maximum`, etc.) and type-generic patterns live. See [One algorithm, many secure types](../tutorials/one-algorithm-many-types.md).

**Use `via_mpc` explicitly** when you have a non-linear or comparison-heavy step inside an otherwise HE-based pipeline. PCA's eigendecomposition is the canonical example. See [MPC and MHE switching](../guides/switching.md).

**Drop into Ciphertensor / MHE** when encoding strategy needs to be controlled, ciphertext levels manually managed, or the matmul cost model tuned. See [Ciphertensor internals](ciphertensor-internals.md) and [Shechi runtime](shechi-runtime.md).

**Use Lattiseq directly** only when extending the cryptographic protocols themselves — new collective operations, custom refresh logic, or low-level debugging of noise/precision issues. See [Lattiseq](lattiseq.md) and [Lattiseq API](../api/lattiseq.md).

## Next steps

- [One algorithm, many secure types](../tutorials/one-algorithm-many-types.md) — How the same code runs on ndarray, Sharetensor, and MPU.
- [Distributed data with Shechi](../tutorials/distributed-data.md) — When to use Shechi's encrypted types.
- [Secure types](../guides/secure-types.md) — MPU/MPP/MPA reference.
