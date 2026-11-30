# Release notes

What changed in each release, newest first. Small fixes are not listed.

## 0.1.7

Released 2026-11-30.

### New

- **The ring is the default modulus.** MPC runs on the ring $\mathbb{Z}_{2^k}$ unless every party passes
  `--use-field`. On the ring, comparisons are about 35 times faster, and with them division, square root, clipping
  and the activations built on comparisons.
- **Decor.** [`sequre.stdlib.nonlinear`](../guides/nonlinear-functions.md) evaluates exp, sigmoid, tanh, the
  trigonometric and hyperbolic functions, division and softmax without a polynomial approximation, in a constant
  number of rounds, with Chebyshev, Fourier and Taylor methods as alternatives. The machine-learning library uses
  it.
- **`@debug`.** [Checks a secure function](../guides/debugging.md) against its plaintext self, statement by
  statement.
- **Party names in TLS.** Every connection now checks that the peer's certificate names the party expected there,
  so a party cannot take another's place.
- **Narrower reveals.** Decrypting a `Ciphertensor` gives each compute party the plaintext of its own ciphertexts
  only, and revealing an `MPA` in the clear discloses the sum and nothing else about the shares.
- **Exact switching.** The switch between ciphertexts and shares encodes exactly, and its masks hide values
  statistically, to $2^{-128}$ in the direction of shares.
- **No GMP.** Sequre no longer uses or loads GMP.
- **Codon 0.20.8.** Sequre now builds on Codon 0.20.8 and uses Codon's own NumPy.
- **Releases for Linux aarch64**, beside Linux x86_64 and macOS arm64. The continuous integration builds and
  smoke-tests all three.
- **Binaries run without the launcher.** `sequre build` links the x86-64 alignment shim into the binary. The binary
  still needs Sequre installed at the same path.
- **Single-key CKKS bootstrapping** in Lattiseq (`bootstrapping.codon`).
- **New examples:** `first_program`, `fixed_point`, `nonlinear_functions`, `debugging`.
- **Restructured documentation**, with a guided path from a first program to a distributed run.

### Security fixes

- **Shares and masks cover the whole modulus.** They were drawn from a range one bit short of it.
- **Private random streams stay private.** After a protocol ran inside the shared stream, a party's private stream
  could become a copy of it, which made the dealer's later masks computable by the compute parties.
- **Collective decryption adds noise to every share**, so that a share no longer gives away its party's key share
  (`SEQURE_SIGMA_SMUDGE`).
- **A failed TLS handshake or send stops the run** instead of counting as success.
- **Lattiseq no longer produces a public key for an all-zero secret.**

### Upgrading from 0.1.6

- **Results differ slightly.** Sequre's default modulus is now the ring; earlier versions ran on the field. The
truncation, the comparisons and the division use other protocols on the ring (the sign test, the normalizer, Decor's
division), so most results agree with the field's within the fixed-point errors, not bit for bit. Some defaults also
choose their method by modulus, and their results then differ by that method's own error: sigmoid's and tanh's
`"auto"` (Decor on the ring, a Chebyshev interpolant on the field), and with them binary `LogReg`'s default and the GWAS
logistic application, which run Decor on the ring and a degree-20 Chebyshev interpolant on the field (it errs by up to
about 1.8e-3 on (-10, 10) and 6e-2 on `LogReg`'s (-50, 10)): their trained coefficients can move by a few percent. Pass
`method=` to keep one method on both moduli. `--use-field` at every party runs the earlier modulus and methods; no run
repeats another bit for bit, since every run draws fresh randomness.
- **`--use-ring` is retired.** The ring is the default, so programs ignore the flag like any flag they do not know.
  The test runner refuses it.
- **All parties need the same version.** The parties now compare their settings when they connect. A party on an
  older version stops the run at start.
- **Certificates must name their party**: `cp<pid>` by default, as a subjectAltName DNS entry or, in a certificate
  without one, as the CN. Certificates made by the earlier `scripts/generate_certs.sh` carry the name in the CN and
  keep working.
- **`@local` and `@online` are deprecated.** They still work, but the documentation covers `@main` only: it runs
  locally with `--local` and as one party of a distributed run with a party ID.
- **Share files must match the modulus.** Share files that the bundled applications wrote under the field are
  refused on the ring. Share the data again, or run with `--use-field`.
- **The seq plugin is no longer bundled.** It does not load on Codon 0.20.
- **`SEQURE_GMP_PATH` has no effect.**

## 0.1.6

Released 2026-07-04.

- A baby-step giant-step kernel for the product of an encrypted matrix with a plaintext one.

## 0.1.5

Released 2026-07-02.

- A fix to the product of a plaintext matrix with an encrypted one.

## Earlier releases

See the [releases on GitHub](https://github.com/0xTCG/sequre/releases).
