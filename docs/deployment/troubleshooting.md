# Troubleshooting

Find the message or symptom you see; each entry gives the cause and the fix. The entries follow the life of a run:
installing and compiling, starting, and running.

## Installing and compiling

### OpenSSL is not found

The Sequre runtime looks for OpenSSL at common paths on Linux and macOS. If it finds none, install OpenSSL and point to it manually:

```bash
# Linux
sudo apt install libssl-dev
export SEQURE_OPENSSL_PATH=/usr/lib/x86_64-linux-gnu/libssl.so.3
export SEQURE_LIBCRYPTO_PATH=/usr/lib/x86_64-linux-gnu/libcrypto.so.3

# macOS
brew install openssl
export SEQURE_OPENSSL_PATH=/opt/homebrew/opt/openssl/lib/libssl.dylib
export SEQURE_LIBCRYPTO_PATH=/opt/homebrew/opt/openssl/lib/libcrypto.dylib
```

### `cannot find plugin 'sequre'`

Codon cannot find Sequre's plugin. Check that:

1. Sequre is installed: `~/.sequre/lib/codon/plugins/sequre/` holds `plugin.toml`, `build/` and `stdlib/`.
2. You run programs with `sequre`, not with a bare `codon`. To use `codon` directly, pass the flags listed under
   [Running `codon` directly](../developers/build-from-source.md#running-codon-directly).

`cannot find plugin 'seq'` means a program asks for the seq plugin, which Sequre no longer bundles: it does not
load on Codon 0.20.

### A Codon library function misbehaves

Sequre makes `+` and `* int` on lists element-wise, for every list in the program, Codon's own library modules included. Library code that builds a list with `[x] * n`, or joins two with `+`, then misbehaves when the program imports Sequre: `np.interp` raises `IndexError` when it has three or more sample points and at least as many query points, and `os.path.relpath` returns a wrong path. In your own code, build such lists with a comprehension (`[x for _ in range(n)]`) or use arrays (`np.zeros(n)`), and avoid those library functions in Sequre programs.

### The program is slow

Sequre compiles in debug mode by default, which is much slower. Build with `-release`; see
[Debug and release](../getting-started/sequre-command.md#debug-and-release).

### Python library errors

`libpython...: cannot open shared object file` and `undefined symbol: PyObject_CallOneArg` are covered in
[Python interop](../guides/python-interop.md#if-it-fails).

## Starting a run

### The parties do not connect

A party prints `Retrying ...` and, after 100 tries, `CP<i> failed to connect to CP<j>`. Check that:

- every party is running, and all were started within about 100 seconds of one another;
- `SEQURE_CP_IPS` is the same at every party, with the addresses in the same order;
- the ports are open between the machines: 9001 to 9003 for three parties (see
  [Network and ports](network.md#ports)).

A host name in `SEQURE_CP_IPS` stops every party at start with `... is not an IPv4 address`.

### Certificate files are missing or expired

Each party needs three files in its certificate directory (`certs/` by default): `ca.pem`, `cp<pid>.pem` and
`cp<pid>-key.pem`. Check that they are there and still valid:

```bash
openssl x509 -in certs/cp0.pem -noout -dates
```

The test script makes certificates that are valid for 365 days (`SEQURE_CERT_DAYS` changes that). To use other
paths or file names, see [TLS certificates](tls.md#settings).

### A peer's certificate is rejected

Every connection between two parties checks that the peer's certificate comes from the CA and names the party it connects as (see [TLS configuration](tls.md#what-a-party-checks)). If it does not, the handshake fails, the party stops, and its error names the connection, the party it expected and OpenSSL's reason:

```
ValueError: TLS handshake with CP1 at CP0 (server side, 0.0.0.0:9001, connection from 10.0.0.12:53418) failed:
CP1's certificate was rejected: hostname mismatch; expected a certificate from the CA in certs/ca.pem that names
"cp1" (SEQURE_PARTY_CERT_NAME sets the names the parties expect) [TLS protocol error; OpenSSL: error:0A000086:SSL
routines::certificate verify failed]
```

The reason after "was rejected:" is OpenSSL's verification result:

| Reason | Cause | Fix |
|---|---|---|
| `hostname mismatch` | The certificate names another party, or not in the form the parties expect | Check its names with `openssl x509 -in certs/cp1.pem -noout -text \| grep -E "Subject:\|DNS:"`: it must carry the name `SEQURE_PARTY_CERT_NAME` gives that party (default `cp1`), as a subjectAltName DNS entry or, if it has none, as the CN. Run every party with the same `SEQURE_PARTY_CERT_NAME`. |
| `unable to get local issuer certificate`, `authority and subject key identifier mismatch`, `certificate signature failure` | The certificate is not signed by the CA in `SEQURE_CA_CERT_FILE` | Give every party the same `ca.pem`, and certificates that CA signed (one run of `generate_certs.sh` for all parties) |
| `certificate has expired`, `certificate is not yet valid` | Outside its validity period | Issue a new one; check the clocks |

When the other side rejected this party, the error says so instead: "`CP0 did not confirm the handshake, so it rejected this party`" or "`CP1 rejected the handshake (with an alert ...)`", followed by the alert OpenSSL received, such as `sslv3 alert bad certificate` or `tlsv1 alert unknown ca`. The reason is then in the other party's error.

The connection's address helps tell a misconfigured party from a stranger: the server side reports where the connection came from.

### Messages about the modulus

Sequre's MPC runs on the power-of-two ring $\mathbb{Z}_{2^L}$ (the default) or on the prime field $2^L - c$
(`--use-field`), never on both in one run. Every party prints the modulus it runs on at start
(`CP1: MPC initialized on the ring 2^174`). These errors name a wrong combination:

| Message | Cause | Fix |
|---|---|---|
| `CP1: the parties' MPC settings differ: CP1 runs on the ring 2^174, CP2 on the field 2^174 - 3: start every party with the same modulus flag (--use-field at every party or at none), from programs built with the same Sequre (an older build may run on the field without a flag)` | the parties were started with different modulus flags, or from programs built with Sequre versions whose default moduli differ (older versions default to the field) (or built with different settings: the message then names `MPC_INT_SIZE` or `DEBUG`). Every party stops at start, before any protocol message | start every party with the same flags, from programs built with the same Sequre |
| `CP1: CP0 did not send its MPC settings at start (it sent a message of 96 bytes where 104 were expected): it runs another version of Sequre` | one party runs a Sequre that does not exchange settings (an older version). The newer parties stop at start; the older one fails at its next receive (an older dealer can run its program to the end first), or on the settings message it does not expect, and then the others report a closed connection | run the same Sequre version at every party |
| `invoke.codon: --use-ring is gone: the ring 2^174 is the default modulus; --use-field runs on the field 2^174 - 3` | the test runner was given the ring's old flag | drop it (the ring is the default), or pass `--use-field` for the field. Programs ignore the old flag like any flag they do not know |
| `Sharetensor +: the operands are on two moduli, the ring 2^174 and the field 2^174 - 3: ...` (also `-`, `*`, `/`, `@`, the comparisons, `dot`, `append`, `extend`, `hstack`, `vstack`, item assignment, and `fp_div`, `decor_div` and `x / sqrt(y)`) | shares built on one modulus (say with `MPC_FIELD_SIZE` passed explicitly) met shares on another (`Sharetensor.enc` takes `mpc.default_mpc_modulus` unless given another) | build both operands on one modulus: drop the explicit modulus, or pass the same one to both |
| `MPCBoolean.fan_in_or: field-only: it needs a prime modulus, and the ring 2^174 is a power of two ...` (also `mod_inv`, `lagrange_interp`, `prefix_or`, `fan_in_and`, `prefix_and`, `less_than_bits`, `demultiplexer`, `MPCFP.__normalizer_even_exp`, and `table_lookup`'s "its tables are built for the field") | a field-only primitive (it interpolates a polynomial, or inverts modulo the modulus) was called on ring shares, or with a power-of-two small modulus. | use the ring's protocol the message names, or run on the field (`--use-field`) |
| `CP1: the gwas share files in tests/data/gwas/input were written with modulus=field (their record, ...), and this run has modulus=ring: share the data again ...` | share files written by `share_data` under one modulus (or share width) read under another | share the data again under the run's modulus (`share_data`), or run under the modulus they were written with |
| `CP1: the gwas share files in tests/data/gwas/input are incomplete: their record (...) says share_data did not finish writing them: ...` | a `share_data` run stopped before it had written all of the party's files | share the data again |
| `... have no record (...): ... this run is on the ring 2^174: ...` (and, on the field, a warning instead) | share files written before Sequre recorded the modulus beside them: field shares, unless that run passed `--use-ring` | share the data again, or read them on the field (`--use-field`) |

### Two local runs disturb each other

Local runs connect their parties through UNIX socket files (`sock.<port>`) in the working directory. The party that creates a file removes it once its peer has connected, so a finished run leaves none behind, and a run that crashed before its parties connected leaves files that the next run in that directory replaces. Two local runs in one directory at the same time use the same file names and can connect to each other's parties: run them in different directories.

## During a run

### The run stops making progress

The parties have usually fallen out of step: one of them skipped an operation that the others performed, so the
others wait for a message that never comes. Look for operations on secure values under a condition on `mpc.pid`.
Every party must make every such call, the dealer included; see
[One program, run by every party](../getting-started/core-concepts.md#one-program-run-by-every-party).

### Segmentation fault in MHE code on x86-64

Codon emits aligned vector moves for heap-resident SIMD vectors (tuples of vectors, struct fields, generator frames), which the garbage collector only 16-byte-aligns, so on x86-64 CPUs with AVX2 or AVX-512 Sequre's MHE/CKKS code crashes with `SIGSEGV` (in `lattiseq.ring.Ring.set_parameters`, during the MHE setup). Sequre's alignment shim, `lib/sequre_align64.so` in the install, over-aligns those allocations: the `sequre` launcher preloads it for `sequre run` and links it into every binary `sequre build` makes, and warns when it is missing. When you run `codon` directly, preload it yourself (`LD_PRELOAD=<install>/lib/sequre_align64.so codon run ...`), or link it into a binary with `codon build -l :sequre_align64.so ...` (it must be in Codon's `lib` directory, as in an installed Sequre). A binary linked with it stops at start if the shim is missing (`sequre_align64.so: cannot open shared object file`). `SEQURE_NO_ALIGN_SHIM=1` makes the launcher neither preload nor link it.

### A nonlinear function refuses an interval or a degree

Before any communication, every party checks the nonlinear function's parameters (see
[Nonlinear functions](../api/nonlinear.md#intervals-clipping-and-admissibility)). A failed check raises `ValueError`
at every party, so the parties stay in step. The messages, and what to do:

| Message (default build, F = 32) | Cause | Fix |
|---|---|---|
| `Decor exp on (-16, 16): h term 0 (dealer side, v in [-8, 24]) reaches 2.651e+10, beyond the fixed-point range 2.147e+09 (MPC_NBIT_K - MPC_NBIT_F - 1 = 31 integer bits); narrow the interval or use another method` | a value the protocol encodes (here a power of $e$ on the dealer's side) leaves the fixed-point range, $2^{K-F-1}$ | narrow the interval (exp up to about ±14 at F = 32), or use a 256-bit build (F = 64) |
| `Decor sigmoid on (-14, 14): the combiner's denominator falls to 8.31e-07, below the division's smallest divisor 9.54e-07 (2^-(F - 12)); narrow the interval or use another method` | sigmoid's or tanh's denominator gets too small to divide by on this interval | narrow the interval (sigmoid up to about ±12.3 at F = 32, tanh about ±6.5) |
| `Decor <function> on <interval>: the estimated worst-case error <bound> exceeds the tolerance <tolerance> times <scale> (max(1, max |f|) on the interval); narrow the interval, pass a larger tolerance or use another method` | `decor_error_bound` exceeds `tolerance` times $\max(1, \max \lvert f \rvert)$ on the interval | narrow the interval, pass a larger `tolerance`, or use another method |
| `nonlinear.exp (chebyshev) on (-20, 20): Clenshaw's intermediates reach 4.411e+09, beyond the fixed-point range 2.147e+09; narrow the interval or lower the degree` | the Chebyshev coefficients are too large for this interval and degree | narrow the interval or lower the degree |
| `nonlinear.sin: Decor's sin takes no interval`, `nonlinear.sin: clip applies to functions on an interval (Decor's sin takes none)`, `nonlinear.sin: Decor takes no degree` | Decor's sin, cos, tan and cot take any input (inv any admissible divisor), and Decor takes no degree | drop the argument, or pick a polynomial method |
| `nonlinear.sigmoid: the auto method picks the Chebyshev degree on field shares itself (method chebyshev takes a degree)` | sigmoid's and tanh's default, `"auto"`, chooses the degree of its field interpolant from Decor's error bound | drop the degree, or pass `method="chebyshev"` with it |
| `nonlinear.exp: the Taylor method takes no default interval (a Taylor polynomial is accurate near its centre only): pass one` | Taylor without an interval | pass an interval that suits the series (well inside its radius around the centre) |
| `via_chebyshev (naive) of degree 44 on (-8, 8): the estimated worst-case error 8.36 exceeds the tolerance 0.000244 ...`, `... the powers or the sum reach ...`, `... the scaling to [-1, 1] errs by up to ...` | the secure-powers evaluation of a Chebyshev or Taylor polynomial: large monomial coefficients, powers of a half-width above 1, or a very wide interval | lower the degree, narrow the interval, or use Clenshaw (Chebyshev) or Decor's evaluation |
| `via_decor: cannot run inside MPCEnv.delayed_truncation(): its internal truncations cannot be deferred` | division, square root, Decor and Chebyshev's recurrence truncate internally | call them outside the `delayed_truncation()` block |

Inputs outside the interval do not raise: with `clip=False` they give method-dependent results (for example, Decor's
bounded functions give $f(x - kp)$ on secure types). Pass `clip=True` when inputs may leave the interval. The
Chebyshev method checks only its range, not its accuracy: an interval that reaches a singularity (log on (0, 8)) is
accepted, and the interpolant is inaccurate near it.

### Results changed after an upgrade

Since the ring became the default modulus, results agree with those of earlier versions within the fixed-point
error, not bit for bit, and a few defaults choose another method. See
[Release notes](../developers/release-notes.md#upgrading-from-016).
