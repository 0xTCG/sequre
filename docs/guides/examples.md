# Examples and applications

The repository ships two sets of programs: short *examples* that you can read in a minute and run as they are, and
full *applications* that carry out complete analyses.

## Examples

Each example is one file in `examples/`, makes its own data and prints its results. Clone the repository and run
any of them locally:

```bash
git clone --depth 1 https://github.com/0xTCG/sequre.git && cd sequre
sequre -release examples/linear_regression.codon --local
```

| File | What it shows |
|---|---|
| `first_program.codon` | An average and a count on secret shares. The [first program](../getting-started/first-program.md) |
| `addmul.codon` | Sums, products and an inner product on shares |
| `fixed_point.codon` | A fixed-point product, a comparison, `!=` and a division. [Tutorial 1](../tutorials/secure-functions.md) |
| `one_algorithm_many_types.codon` | One function on an `ndarray`, a `Sharetensor` and an `MPU`. [Tutorial 2](../tutorials/one-algorithm-many-types.md) |
| `linear_regression.codon` | Two hospitals train a regression on an `MPU`. [Tutorial 3](../tutorials/distributed-data.md) |
| `collective_load.codon` | Each party's file loaded into an `MPU` and into shares. [Tutorial 4](../tutorials/loading-private-data.md) |
| `credit_scoring.codon` | A neural network trained on an `MPU` |
| `genetic_kinship.codon` | Pairwise kinship coefficients on encrypted genotypes |
| `nonlinear_functions.codon` | sigmoid on three types and by two methods; sin, log and softmax on shares |
| `debugging.codon` | `@debug` finding a planted bug. [Debugging](debugging.md) |

The three that use shares only (`first_program`, `addmul`, `fixed_point`) start faster with `--skip-mhe-setup`.
A run takes a minute or two, most of it compilation.

Except for `collective_load.codon`, the examples make up their data in the program: constants, or draws from a
random stream that all parties share. That is convenient for a demonstration and is not how private data enters a
real run; see
[Data in and out](../deployment/data.md).

## Applications

The programs in `applications/` are the analyses Sequre was built for and evaluated on.

| Application | File | What it computes | Built from |
|---|---|---|---|
| Credit scoring | `credit_score.codon` | A classifier of credit risk | `Sequential` neural network |
| Drug-target interaction | `dti.codon` | Predicts which compounds bind which targets | Neural network |
| Genome-wide association | `gwas.codon` | Association of genetic variants with a trait | PCA, Cochran-Armitage trend test |
| Association by logistic regression | `gwas_logreg.codon` | One logistic regression per variant | `LogReg` |
| Kinship | `king.codon` | KING-robust kinship coefficients | Linear algebra |
| Genotype imputation | `genotype_imputation.codon` | Fills in missing genotypes across cohorts | `LinReg` |
| Multiple imputation | `mi.codon` | Imputation of missing data, combined by Rubin's rules | `Imputer`, `MI`, `MICE` |
| MNIST | `mnist.codon` | Handwritten-digit classification | Multinomial `LogReg` |
| Metagenomic classification | `ganon.codon` | Classifies sequencing reads | `Sharetensor` arithmetic |
| Metagenomic binning | `opal.codon` | Bins sequencing reads | Linear SVM |
| Implicit image representation | `siren.codon` | Fits an image with a sine-activated network | `Sequential` with Decor's sin |

Several are written for any tensor type, in the spirit of
[one algorithm, many types](../tutorials/one-algorithm-many-types.md). The larger ones take their datasets and
settings from the files in `applications/config/`. Most are driven by the test and benchmark runner (`opal.codon`
and `ganon.codon` have no selector there yet):

```bash
sequre run -release scripts/invoke.codon run-benchmarks --local --king
```

[Tests and benchmarks](../developers/testing.md) lists the runner's selectors.

## Patterns worth copying

- **Rows that stay with their owner.** `MPU(mpc, my_rows, "partition")` in the examples, `MPU.collective_load` in
  practice.
- **One function, several types.** Write the algorithm with `@sequre` and no type names, test it on plaintext, then
  switch the input.
- **A step in MPC inside an encrypted pipeline.** Sequre's PCA switches with [`via_mpc`](switching.md) for its
  orthonormalization and eigendecomposition.
- **Models from the library.** `LinReg`, `LogReg`, `Sequential` and PCA from
  [`sequre.stdlib.learn`](machine-learning.md).
