# Sequre with Shechi

Sequre is a Python-like language and compiler for secure computation. You write an algorithm once, and the parties
that hold the data run it together without showing one another their inputs. Shechi, Sequre's multiparty homomorphic
encryption (MHE) layer, takes the same code to large datasets that are spread across those parties. Programs compile
to native code with [Codon](https://github.com/exaloop/codon).

```python title="examples/first_program.codon"
--8<-- "examples/first_program.codon"
```

```bash
sequre examples/first_program.codon --local --skip-mhe-setup
```

`--local` runs all three parties on your machine. Each compute party prints the average, 59.1875, and the count, 2.
The two functions never see a salary: they compute on secret shares, and only their results are revealed. The salaries
are written into this program to keep it short; [Loading each party's data](tutorials/loading-private-data.md) shows
inputs that only their owner holds.

## The pieces

| Name | What it is | Where you meet it |
|---|---|---|
| **Sequre** | The language, compiler and runtime. Secure multiparty computation (MPC) on additive secret shares. | `@sequre` functions, `Sharetensor` |
| **Shechi** | The MHE layer: tensors distributed over the parties and encrypted under a key that no single party holds, with automatic switching between MHE and MPC. | `MPU`, `MPP`, `MPA`, `Ciphertensor` |
| **Decor** | Nonlinear functions (exp, sigmoid, sin, division and more) computed without a polynomial approximation, to fixed-point precision, in a constant number of rounds. | `sequre.stdlib.nonlinear` |
| **Lattiseq** | The CKKS engine beneath Shechi. | `sequre.lattiseq` |

[Architecture](security/architecture.md) shows how they fit together and lists the papers behind each.

## Start here

1. [Install Sequre](getting-started/installation.md) with one command.
2. Run [your first program](getting-started/first-program.md) on one machine.
3. Read the [core concepts](getting-started/core-concepts.md): parties, secure types, and who learns what.
4. Follow the [tutorials](tutorials/secure-functions.md), which end with the same program running
   [across machines](tutorials/running-across-machines.md).

Then pick what you need:

- **[Guides](guides/secure-types.md)** for single topics: nonlinear functions, machine learning, debugging, performance.
- **[Deployment](deployment/model.md)** for the network, certificates, data and configuration of a real run.
- **[Security and concepts](security/security-model.md)** for the threat model and what each guarantee rests on.
- **[Reference](api/index.md)** for every type, function and setting.

## What ships with it

Sequre comes with linear algebra, statistics and machine learning on secure types (linear and logistic regression,
PCA, linear SVM, neural networks, multiple imputation), and with complete pipelines from genomics and medicine
(genome-wide association, kinship estimation, drug-target interaction, metagenomic classification). See
[Examples and applications](guides/examples.md).

## Platforms

Linux (x86_64 and aarch64) and macOS 15 or later (Apple Silicon).
