# Tests and benchmarks

Sequre's tests and benchmarks are Sequre programs, started through one runner. This page shows how to run them and
how to check the documentation.

## The test runner

From the repository root:

```bash
sequre run scripts/invoke.codon run-tests --local --all
sequre run scripts/invoke.codon run-tests --local --all --use-field
```

The first line runs every test on the default modulus, the ring. The second covers the protocols that only the
field uses. Select groups instead of `--all` to run less:

```bash
sequre run scripts/invoke.codon run-tests --local --sharetensor --mpc
```

Give at least one selector. The runner stops before it starts any party if a flag is unknown, if the command does
not run it, or if no selector is given. `sequre run scripts/invoke.codon --help` lists the selectors of each command.

### Selectors

| Flag | Selects | `run-tests` | `run-benchmarks` |
|---|---|:-:|:-:|
| `--all` | Everything the command runs | ✓ | ✓ |
| `--unit` | All unit tests except `--bootstrapping` | ✓ | |
| `--e2e` | All end-to-end tests | ✓ | |
| `--helpers` | Helper utilities | ✓ | |
| `--primitives` | MPC primitives | ✓ | |
| `--he` | Homomorphic encryption | ✓ | |
| `--bootstrapping` | CKKS bootstrapping (about two minutes) | ✓ | |
| `--mpc` | MPC protocols (in `run-tests`, includes the MHE tests) | ✓ | ✓ |
| `--mhe` | Multiparty HE protocols | ✓ | ✓ |
| `--sharetensor` | Sharetensor operations | ✓ | |
| `--ciphertensor` | Ciphertensor operations | ✓ | |
| `--mpp` | MPP operations | ✓ | |
| `--mpa` | MPA operations | ✓ | |
| `--mpu` | MPU operations | ✓ | |
| `--ir-passes` | Compiler IR passes | ✓ | |
| `--debugger` | The `@debug` checks, on shares and on encrypted types | ✓ | |
| `--stdlib-builtin` | Secure stdlib built-in functions | ✓ | ✓ |
| `--bitwise` | Bitwise (XOR) MPC, the ring sign test and normalizer, Decor division | ✓ | |
| `--decor` | Decor nonlinear functions, Fourier, Taylor and Chebyshev evaluation | ✓ | |
| `--nonlinear` | The nonlinear-function API (`sequre.stdlib.nonlinear`) over plaintext and every secure type | ✓ | |
| `--activations` | Neural-net activations and their derivatives (ndarray, Sharetensor, MPU; Decor and Chebyshev) | ✓ | |
| `--lattiseq` | Lattiseq CKKS engine | | ✓ |
| `--lattiseq-mult3` | Lattiseq 3-way multiplication | | ✓ |
| `--lin-alg` | Linear algebra | ✓ | ✓ |
| `--lin-reg` | Linear regression | ✓ | |
| `--log-reg` | Logistic regression | ✓ | |
| `--lsvm` | Linear SVM | ✓ | |
| `--neural-net` | Neural network | ✓ | |
| `--mi` | Multiple imputation | ✓ | ✓ |
| `--pca` | PCA | ✓ | ✓ |
| `--king` | KING kinship | ✓ | ✓ |
| `--gwas` | GWAS | ✓ | |
| `--siren` | SIREN on a synthetic image (Decor; Chebyshev on the default interval, and on the reduced interval on the ring) | ✓ | |
| `--gwas-logreg` | GWAS by logistic association on simulated data (Decor and Chebyshev) | ✓ | |
| `--gwas-with-norm` | GWAS with normalization | | ✓ |
| `--gwas-without-norm` | GWAS without normalization | | ✓ |
| `--credit-score` | Credit score application | | ✓ |
| `--dti` | Drug-target interaction | ✓ | ✓ |
| `--genotype-imputation` | Genotype imputation | | ✓ |
| `--mnist` | MNIST classification | | ✓ |
| `--ablation` | Ablation studies | | ✓ |

`--opal` and `--ganon` currently have no runner.

## Distributed-mode tests

The runner's groups start the parties on one machine over UNIX sockets. `tests/network/test_tls.sh` tests what they
do not: it runs every party as a process of its own on 127.0.0.1, over TCP with TLS, with fresh certificates,
including runs with wrong certificates that must be rejected.

```bash
tests/network/test_tls.sh            # all scenarios, about three minutes
tests/network/test_tls.sh --list     # their names
```

It needs ports 9001 to 9006 free.

## Benchmarks

Two tools measure performance.

**Application benchmarks** run the full applications through the same runner:

```bash
sequre run -release scripts/invoke.codon run-benchmarks --local --king
```

**The regression suite** times individual protocols and operations, many repetitions each, with the parties pinned
to fixed cores so that two runs can be compared:

```bash
scripts/bench.sh list                          # the cases
scripts/bench.sh run --label before            # results in results/bench/before/
scripts/bench.sh compare results/bench/before results/bench/after
```

The timings of the nonlinear functions quoted in these pages come from this suite. The header of `scripts/bench.sh` documents
its options.

## The smoke test

`scripts/smoke_test.sh <install prefix>` checks an installed release: that its binaries fit the machine, that
`sequre run` and `sequre build` work, and that built binaries run in a clean environment.

## Continuous integration

`.github/workflows/ci.yml` runs on pull requests and on release tags. For Linux x86_64, Linux aarch64 and macOS
arm64 it builds the release archive, installs it into a clean prefix with the installer and runs the smoke test. A
`v*` tag also publishes the archives as a GitHub release. A separate job builds this documentation in strict mode.

## The documentation

The pages are Markdown in `docs/`, built with MkDocs and the Material theme; `mkdocs.yml` holds the navigation.

```bash
pip install -r docs/requirements.txt
mkdocs serve                  # preview at http://127.0.0.1:8000
mkdocs build --strict         # what the CI runs: a broken link or anchor fails the build
```

Complete programs in the pages are not copies. They are included from `examples/` when the site is built, so the
documentation always shows the code that runs. `scripts/check_docs.sh` builds the site in strict mode and then runs
every example the pages include.

The site is published by hand, with `mkdocs gh-deploy`.

When you write a page:

1. Open with one sentence on what the page lets the reader do, then show an example, then explain.
2. Give each fact one home, and link to it from elsewhere.
3. Keep how-to in the guides, signatures and edge cases in the reference, mechanisms in the Developers pages, and
   history in the release notes.
4. Keep table cells short. Anything longer becomes a subsection.
5. Write in the present tense, to "you", with one term per thing; the [glossary](../security/glossary.md) fixes them.
6. Include programs from `examples/` instead of pasting them, and show the output of a real run.
