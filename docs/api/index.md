# Reference

Every public type, function and setting, for looking things up. To learn Sequre, start with the
[tutorials](../tutorials/secure-functions.md) and the [guides](../guides/secure-types.md).

## Secure types

| Page | Describes |
|---|---|
| [Sharetensor](sharetensor.md) | Tensors of additive secret shares |
| [MPU](mpu.md) | Shechi's distributed tensor: a union of the next two |
| [MPP](mpp.md) | A tensor whose rows are partitioned among the parties |
| [MPA](mpa.md) | A tensor held as one share per party |
| [Ciphertensor](ciphertensor.md) | A tensor of CKKS ciphertexts at one party |

## Runtime

| Page | Describes |
|---|---|
| [The `mpc` environment](mpc/index.md) | `MPCEnv`, its fields and context managers |
| [Arithmetic and polynomials](mpc/arithmetic.md) | `mpc.arithmetic`, `mpc.polynomial` |
| [Comparisons and bits](mpc/boolean.md) | `mpc.boolean`, `mpc.bitwise`, and the module `sequre.mpc.collections` |
| [Fixed point](mpc/fp.md) | `mpc.fp` |
| [Communication](mpc/comms.md) | `mpc.comms` |
| [MHE](mpc/mhe.md) | `mpc.mhe` |
| [Randomness](mpc/randomness.md) | `mpc.randomness` |
| [Statistics](mpc/stats.md) | `mpc.stats` |
| [Decorators](decorators.md) | `@main`, `@sequre`, `@debug`, `@flatten` |
| [Debugger](debugger.md) | The report, limits and switches of `@debug` |

## Libraries

| Page | Describes |
|---|---|
| [Standard library](stdlib.md) | Sign, maximum, clip, matrix inverse, linear algebra, fixed-point division, bit protocols |
| [Nonlinear functions](nonlinear.md) | `sequre.stdlib.nonlinear` and the Decor package |
| [Machine learning](learn.md) | Regression, SVM, PCA, imputation, neural networks |
| [Lattiseq](lattiseq.md) | The CKKS engine |

Settings are listed under [Configuration](../deployment/configuration.md), and the command line under
[The `sequre` command](../getting-started/sequre-command.md).
