# Sequre with Shechi

### [Docs](https://0xTCG.github.io/sequre/)  ·  [Papers](#citations)  ·  [Examples](examples/)

## What is Sequre?

Sequre is a Python-like language and compiler for secure computation. You write an algorithm once, and the parties
that hold the data run it together without showing one another their inputs. Shechi, Sequre's multiparty homomorphic
encryption (MHE) layer, takes the same code to large datasets that are spread across those parties.

Programs compile to native machine code via [Codon](https://github.com/exaloop/codon), with no interpreter at run
time.

```python
from sequre import main, sequre, Sharetensor


@sequre
def average(mpc, salaries):
    return salaries.sum() / len(salaries)


@sequre
def count_above(mpc, salaries, threshold):
    return (salaries > threshold).sum()


@main
def run(mpc):
    salaries = Sharetensor.enc(mpc, [52.0, 61.5, 48.25, 75.0])

    print(f"CP{mpc.pid}:\taverage salary: {average(mpc, salaries).reveal(mpc)}")
    print(f"CP{mpc.pid}:\tsalaries above 60: {count_above(mpc, salaries, 60.0).reveal(mpc)}")


run()
```

## Goals

- 🐍 **Pythonic**: write secure computations in familiar Python syntax, with no cryptographic boilerplate
- 🚀 **Fast**: compiled to native code; outperforms interpreter-based MPC frameworks by orders of magnitude
- 🔀 **Unified**: secret sharing and multiparty homomorphic encryption in one framework, with automatic switching
  between them inside a single program
- 🌐 **Distributed by design**: each party keeps its own data; the same program runs on one machine for development
  and across machines for real
- 🧩 **Batteries included**: linear algebra, statistics, machine learning (linear and logistic regression, PCA, SVM,
  neural networks) and biomedical pipelines (GWAS, DTI, metagenomic binning, kinship estimation)
- 📈 **Exact nonlinear functions**: exp, sigmoid, tanh, trigonometric and hyperbolic functions, division and softmax
  by [Decor](https://0xTCG.github.io/sequre/guides/nonlinear-functions/), in a constant number of rounds, with
  Chebyshev, Fourier and Taylor approximations as alternatives
- 🔒 **Secure by default**: mutual TLS between parties, automatic key management, cryptographically secure randomness

## Quick start

**Supported platforms:** Linux (x86_64, aarch64) and macOS 15 or later (Apple Silicon / arm64).

Install Sequre (Codon included):

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/0xTCG/sequre/develop/scripts/install.sh)"
```

This installs to `~/.sequre` and offers to add it to your `PATH`. See
[Installation](https://0xTCG.github.io/sequre/getting-started/installation/) for the options, and
[Build from source](https://0xTCG.github.io/sequre/developers/build-from-source/) if you need it.

> **Note:** The installer installs the latest release, and this README describes the development version. What is
> new since the last release, and so needs a build from source until the next one, is listed in the
> [release notes](https://0xTCG.github.io/sequre/developers/release-notes/).

Run the program above, which is `examples/first_program.codon`:

```bash
git clone --depth 1 https://github.com/0xTCG/sequre.git && cd sequre
sequre examples/first_program.codon --local --skip-mhe-setup
```

`--local` runs all parties on your machine. `sequre` first compiles the program to native code, which takes well
under a minute. [Your first program](https://0xTCG.github.io/sequre/getting-started/first-program/) explains every
line.

Or compile to a binary and run it:

```bash
sequre build -release examples/first_program.codon -o first_program
./first_program --local --skip-mhe-setup
```

> **Important:** Sequre compiles in **debug mode by default**, which gives backtraces and slow code. Use `-release`
> for benchmarks and real runs.

## From one machine to several

The same program runs distributed, with each party on its own machine. Give every party the list of addresses and
its own ID:

```bash
SEQURE_CP_IPS=192.168.0.1,192.168.0.2,192.168.0.3 ./first_program <party ID> --skip-mhe-setup
```

Parties of a distributed run talk over mutual TLS, so each needs a certificate that names it, from a CA all parties
trust. `scripts/generate_certs.sh` makes certificates for testing; for real data use your own CA. The tutorial
[Running across machines](https://0xTCG.github.io/sequre/tutorials/running-across-machines/) walks through the
whole setup, and [Deployment](https://0xTCG.github.io/sequre/deployment/model/) covers production.

## Examples

The [examples/](examples/) directory has self-contained programs. Each makes its own data, runs locally and prints
its results. For complete analyses, see [applications/](applications/).

| Example | File | What it shows |
|---|---|---|
| First program | `examples/first_program.codon` | An average and a count on secret shares |
| Simple expressions | `examples/addmul.codon` | Sums, products and an inner product on shares |
| Fixed point | `examples/fixed_point.codon` | A fixed-point product, a comparison, `!=` and a division |
| One algorithm, many types | `examples/one_algorithm_many_types.codon` | One function on `ndarray`, `Sharetensor` and `MPU` |
| Linear regression | `examples/linear_regression.codon` | Two hospitals train a model on an `MPU` |
| Loading private data | `examples/collective_load.codon` | Each party's own files, loaded with `collective_load` |
| Credit scoring | `examples/credit_scoring.codon` | A neural network trained on an `MPU` |
| Genetic kinship | `examples/genetic_kinship.codon` | Pairwise kinship on encrypted genotypes |
| Nonlinear functions | `examples/nonlinear_functions.codon` | sigmoid, sin, log and softmax by Decor and by Chebyshev |
| Debugging | `examples/debugging.codon` | `@debug` finds the statement where a secure run goes wrong |

```bash
sequre examples/addmul.codon --local --skip-mhe-setup
sequre examples/fixed_point.codon --local --skip-mhe-setup
sequre -release examples/one_algorithm_many_types.codon --local
sequre -release examples/linear_regression.codon --local
sequre -release examples/collective_load.codon --local
sequre -release examples/credit_scoring.codon --local
sequre -release examples/genetic_kinship.codon --local
sequre -release examples/nonlinear_functions.codon --local
sequre examples/debugging.codon --local
```

Except for `collective_load.codon`, the examples make up their data in the program: constants, or draws from a
random stream that all parties share. In a real deployment each party loads data that only it holds; see
[Loading each party's data](https://0xTCG.github.io/sequre/tutorials/loading-private-data/).

## Documentation

[0xTCG.github.io/sequre](https://0xTCG.github.io/sequre/) has the
[tutorials](https://0xTCG.github.io/sequre/tutorials/secure-functions/),
[guides](https://0xTCG.github.io/sequre/guides/secure-types/),
[deployment](https://0xTCG.github.io/sequre/deployment/model/) and
[security](https://0xTCG.github.io/sequre/security/security-model/) pages, and the
[reference](https://0xTCG.github.io/sequre/api/).

## Citations

- **Decor** (IEEE S&P 2026):  
  Smajlović H, Sheng K, Antonopoulos T, Piskac R, Cho H.  
  [Decor: Delegated Computation on Randomness for Secure Evaluation of Nonlinear Functions.](https://www.computer.org/csdl/proceedings-article/sp/2026/606500d301/2hBEtaZLbXO)  
  *IEEE Symposium on Security and Privacy*, 2026.

- **Shechi** (USENIX Security 2025):  
  Smajlović H, Froelicher D, Shajii A, Berger B, Cho H, Numanagić I.  
  [Shechi: a secure distributed computation compiler based on multiparty homomorphic encryption.](https://dl.acm.org/doi/10.5555/3766078.3766473)  
  *34th USENIX Security Symposium*, 2025.

- **Sequre** (Genome Biology 2023):  
  Smajlović H, Shajii A, Berger B, Cho H, Numanagić I.  
  [Sequre: a high-performance framework for secure multiparty computation enables biomedical data sharing.](https://link.springer.com/article/10.1186/s13059-022-02841-5)  
  *Genome Biology*, 2023.

## Acknowledgements

This project was supported by:

- 🇺🇸 National Science Foundation (NSF)
- 🇺🇸 National Institutes of Health (NIH)
- 🇨🇦 Natural Sciences and Engineering Research Council (NSERC)
- 🇨🇦 Canada Research Chairs
- 🇨🇦 Canada Foundation for Innovation
- 🇨🇦 B.C. Knowledge Development Fund

Built via [Codon](https://github.com/exaloop/codon).
