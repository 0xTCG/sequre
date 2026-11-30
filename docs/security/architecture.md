# Architecture

Sequre is built in layers. You write at the top, and each layer below is there when you need more control. This
page shows the layers, how Sequre and Shechi relate, and where each part was published.

## The stack

```mermaid
flowchart TD
    A["Your program<br/>@sequre functions on Sharetensor and MPU"]
    B["Compiler plugin<br/>turns operators on shares and ciphertexts into protocol calls"]
    C["Runtime: the mpc environment<br/>parties, network, randomness, MPC protocols, Shechi's MHE protocols"]
    D["Ciphertensor<br/>tensors of ciphertexts, their layouts and matrix kernels"]
    E["Lattiseq<br/>CKKS: rings, keys, encoding, evaluation, multiparty protocols"]
    A --> B --> C --> D --> E
```

**Your program.** Functions marked `@sequre`, written with ordinary operators on secure types. Most code stays
here.

**The compiler plugin.** Sequre is a plugin of the [Codon](https://github.com/exaloop/codon) compiler. During
compilation it rewrites the operators on shares and ciphertexts into calls of the right protocol; Shechi's
distributed types bring their own. So the same source runs on plaintext, shares and encrypted data. The result is
native code with no interpreter.

**The runtime.** The `mpc` object that every secure function receives. It knows the party, holds the connections
and the random streams, and provides the protocols in modules: arithmetic and comparisons on shares, fixed point,
and `mpc.mhe` for Shechi's collective key generation, decryption, refresh and switching.

**Ciphertensor.** A tensor of CKKS ciphertexts with a layout (by rows, columns or diagonals) and matrix-product
kernels for each combination of layouts.

**Lattiseq.** The CKKS scheme itself, written in Codon after the Go library
[Lattigo](https://github.com/tuneinsight/lattigo): polynomial rings, keys, encoding, the evaluator, and the
multiparty protocols.

[Down the stack](../developers/stack.md) follows two operations through all five layers.

## Sequre and Shechi

Sequre began as a framework for MPC on secret shares. Shechi added multiparty homomorphic encryption and made the
two work as one system.

| | Secret shares | Shechi |
|---|---|---|
| Mechanism | Additive secret sharing over a ring (or a prime field) | Multiparty CKKS encryption, with MPC for what encryption cannot do |
| Types | `Sharetensor` | `MPU`, `MPP`, `MPA`, `Ciphertensor` |
| Where the data is | Shares at every compute party | At its owner, encrypted when needed |
| Multiplication | A protocol among the parties, with the dealer's randomness | Local work on ciphertexts, with keys the parties made together |
| Comparisons and other nonlinear steps | Protocols on shares | A switch to shares and back |
| Arithmetic | Fixed point, exact | Approximate |
| Suited to | Small and medium data, comparison-heavy logic | Data spread across parties, large linear algebra |

Two more names complete the picture:

- **Decor** evaluates nonlinear functions on shares without a polynomial approximation, to fixed-point precision
  and in a constant number of rounds. It is the default method of
  [`sequre.stdlib.nonlinear`](../guides/nonlinear-functions.md).
- **Lattiseq** is the engine under Shechi described above.

## From source to a running party

1. Codon parses and type-checks the program together with Sequre's library, which is itself written in Codon.
2. Sequre's compiler passes rewrite the functions marked `@sequre`, and add the checks of `@debug` functions.
3. Codon optimizes and emits native code.
4. At start the program reads its party ID and flags, connects to the other parties, and runs.

[Compiler passes](../developers/compiler-passes.md) describes step 2.

## Papers

- **Decor.** Smajlović H, et al. *IEEE Symposium on Security and Privacy*, 2026.
- **Shechi.** Smajlović H, Froelicher D, Shajii A, Berger B, Cho H, Numanagić I.
  [Shechi: a secure distributed computation compiler based on multiparty homomorphic encryption](https://dl.acm.org/doi/10.5555/3766078.3766473).
  *34th USENIX Security Symposium*, 2025.
- **Sequre.** Smajlović H, Shajii A, Berger B, Cho H, Numanagić I.
  [Sequre: a high-performance framework for secure multiparty computation enables biomedical data sharing](https://link.springer.com/article/10.1186/s13059-022-02841-5).
  *Genome Biology*, 2023.
