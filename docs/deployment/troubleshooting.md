# Troubleshooting

Find the error message or symptom you see below for its cause and fix. Entries follow the lifecycle of a run: installing/compiling, starting up, and executing.

## Installing and compiling

### OpenSSL is not found

The Sequre runtime searches standard Linux and macOS library paths for OpenSSL 3. If it finds none, install OpenSSL and point to both libraries explicitly:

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

Codon cannot locate Sequre's compiler plugin:

1. Verify Sequre is installed (`~/.sequre/lib/codon/plugins/sequre/` contains `plugin.toml`, `build/`, and `stdlib/`).
2. Run programs with `sequre`, not bare `codon`. If you must invoke `codon` directly, pass the flags listed in [Running `codon` directly](../developers/build-from-source.md#running-codon-directly).

*(If you see `cannot find plugin 'seq'`, the program requests the legacy `seq` plugin, which Sequre no longer bundles because it does not load on Codon `0.20`.)*

### A Codon library function misbehaves

Sequre overrides `+` and `* int` on lists to operate **element-wise** across the entire program, including Codon's standard library. Standard-library functions that construct lists via `[x] * n` or concatenate via `list_a + list_b` misbehave when Sequre is imported (for example, `np.interp` raises `IndexError` with 3+ sample and query points, and `os.path.relpath` returns a wrong path).

- In your own code, build repeated lists with comprehensions (`[x for _ in range(n)]`) or use NumPy arrays (`np.zeros(n)`).
- Avoid affected standard-library helpers in Sequre programs.

### The program is slow

Sequre compiles in debug mode by default, which is much slower than optimized builds. Pass `-release` for benchmarks and real workloads; see [Debug and release](../getting-started/sequre-command.md#debug-and-release).

### Python library errors

`libpython...: cannot open shared object file` and `undefined symbol: PyObject_CallOneArg` are covered in [Python interop](../guides/python-interop.md#if-it-fails).

## Starting a run

### The parties do not connect

A party prints `Retrying ...` and eventually stops with `CP<i> failed to connect to CP<j>`. Check that:

- All parties are running and were started within ~100 seconds of each other.
- `SEQURE_CP_IPS` is identical at every party, in the same party order.
- TCP ports (`9001`–`9003` for three parties) are open between machines; see [Network and ports](network.md#ports).

*(A hostname in `SEQURE_CP_IPS` fails immediately at startup with `... is not an IPv4 address`.)*

### Certificate files are missing or expired

Each party expects `ca.pem`, `cp<pid>.pem`, and `cp<pid>-key.pem` in its certificate directory (`certs/` by default). Verify validity dates with:

```bash
openssl x509 -in certs/cp0.pem -noout -dates
```

`generate_certs.sh` issues certificates valid for 365 days (`SEQURE_CERT_DAYS` changes this). See [TLS certificates](tls.md#settings) to customize paths or filenames.

### A peer's certificate is rejected

Every TLS connection verifies that the peer's certificate is signed by the shared CA and names the expected party (see [What a party checks](tls.md#what-a-party-checks)). On failure, the party logs the connection, expected party, and OpenSSL reason:

```
ValueError: TLS handshake with CP1 at CP0 (server side, 0.0.0.0:9001, connection from 10.0.0.12:53418) failed:
CP1's certificate was rejected: hostname mismatch; expected a certificate from the CA in certs/ca.pem that names
"cp1" (SEQURE_PARTY_CERT_NAME sets the names the parties expect) [TLS protocol error; OpenSSL: error:0A000086:SSL
routines::certificate verify failed]
```

| OpenSSL reason | Cause | Fix |
|---|---|---|
| `hostname mismatch` | Certificate names the wrong party or format | Check SAN/CN with `openssl x509 -in certs/cp1.pem -noout -text \| grep -E "Subject:\|DNS:"`; ensure every party uses the same `SEQURE_PARTY_CERT_NAME` (default `cp{pid}`). |
| `unable to get local issuer certificate`, `authority and subject key identifier mismatch`, `certificate signature failure` | Certificate not signed by `SEQURE_CA_CERT_FILE` | Distribute the same `ca.pem` and certificates signed by that CA (e.g., one `generate_certs.sh` run). |
| `certificate has expired`, `certificate is not yet valid` | Certificate outside validity window | Re-issue the certificate and verify system clocks. |

If the **remote** party rejected you (`CP0 did not confirm the handshake...` or `CP1 rejected the handshake (with an alert ...)`), check the error printed on the peer's side. Note that server-side messages include the incoming peer IP so you can distinguish misconfigured peers from unexpected connections.

### Messages about the modulus

Sequre's MPC runs on either the ring $\mathbb{Z}_{2^L}$ (default) or the prime field $2^L - c$ (`--use-field`), never both in one run. Every party prints its modulus at startup (e.g., `CP1: MPC initialized on the ring 2^174`).

- **`the parties' MPC settings differ`** — Parties were launched with different flags (`--use-field` on some only), or compiled with different Sequre versions or `MPC_INT_SIZE` / `DEBUG` constants. Every party aborts before any protocol message.
    - *Fix:* Start every party with identical flags using binaries built from the same Sequre version and constants.
- **`CP0 did not send its MPC settings at start (it sent a message of 96 bytes where 104 were expected)`** — One party runs an older Sequre release that does not exchange startup settings.
    - *Fix:* Upgrade all parties to the same Sequre version.
- **`invoke.codon: --use-ring is gone`** — The test runner was passed the retired `--use-ring` flag.
    - *Fix:* Omit it (ring is now the default), or pass `--use-field` for the field.
- **`Sharetensor +: the operands are on two moduli` *(and `-`, `*`, `/`, `@`, comparisons, `dot`, `append`, `extend`, `hstack`, `vstack`, item assignment, `fp_div`, `decor_div`, `x / sqrt(y)`)*** — Shares created on one modulus (e.g., explicit `MPC_FIELD_SIZE`) met shares on another (`mpc.default_mpc_modulus`).
    - *Fix:* Build both operands on the same modulus.
- **`MPCBoolean.fan_in_or: field-only` *(and `mod_inv`, `lagrange_interp`, `prefix_or`, `fan_in_and`, `prefix_and`, `less_than_bits`, `demultiplexer`, `MPCFP.__normalizer_even_exp`, `table_lookup`)*** — A field-only primitive was called on ring shares or with a power-of-two small modulus.
    - *Fix:* Use the ring protocol named in the error, or run with `--use-field`.
- **`the ... share files ... were written with modulus=field ... and this run has modulus=ring`** — Pre-shared files written by `share_data` do not match the current modulus or share width.
    - *Fix:* Re-run `share_data` under the target modulus, or pass `--use-field`.
- **`the ... share files ... are incomplete`** — A previous `share_data` run aborted before writing every file.
    - *Fix:* Re-run `share_data`.
- **`... have no record ... this run is on the ring 2^174`** — Legacy share files written before Sequre recorded modulus metadata (usually field shares unless `--use-ring` was used).
    - *Fix:* Re-share the data or run with `--use-field`.

### Two local runs disturb each other

Local runs communicate through `sock.<port>` UNIX socket files in the current working directory. Finished runs remove their sockets, and crashed runs have stale sockets overwritten on the next start, so two concurrent local runs in the same directory will interfere. Run concurrent local jobs in separate directories.

## During a run

### The run stops making progress

The parties have fallen out of step: one party skipped a collective or secure operation that the others executed, leaving peers blocked waiting for a message. Check for operations on secure values guarded by `mpc.pid`; every party (including CP0) must execute the same sequence of secure calls. See [One program, run by every party](../getting-started/core-concepts.md#one-program-run-by-every-party).

### Segmentation fault in MHE code on x86-64

On x86-64 CPUs with AVX2 or AVX-512, Codon emits aligned SIMD moves for heap-allocated vectors (tuples of vectors, struct fields, generator frames) while its GC only 16-byte-aligns allocations. Without Sequre's alignment shim (`lib/sequre_align64.so`), MHE/CKKS code crashes with `SIGSEGV` (typically in `lattiseq.ring.Ring.set_parameters` during MHE setup).

- **`sequre run` / `sequre build`:** Automatically preloads or links `sequre_align64.so` (and warns if missing; set `SEQURE_NO_ALIGN_SHIM=1` to disable). Built binaries linked with the shim require `sequre_align64.so` in Codon's `lib` directory at runtime.
- **Invoking `codon` directly:** Preload with `LD_PRELOAD=<install>/lib/sequre_align64.so codon run ...`, or link with `codon build -l :sequre_align64.so ...`.

### A nonlinear function refuses an interval or a degree

Before any communication, every party validates the function's public parameters ([Intervals, clipping and admissibility](../api/nonlinear.md#intervals-clipping-and-admissibility)) and raises `ValueError` uniformly if they are inadmissible:

- **`h term ... reaches ..., beyond the fixed-point range ...`** — A value encoded by Decor (e.g., $e^v$ on the dealer side) overflows $2^{K - F - 1}$.
    - *Fix:* Narrow the interval (`exp` allows up to about `±14` at $F = 32$), switch methods, or use a 256-bit build ($F = 64$).
- **`the combiner's denominator falls to ..., below the division's smallest divisor ...`** — `sigmoid` or `tanh`'s denominator drops below $2^{-(F - 12)}$.
    - *Fix:* Narrow the interval (`sigmoid` allows up to about `±12.3` and `tanh` up to `±6.5` at $F = 32$), or switch methods.
- **`the estimated worst-case error ... exceeds the tolerance ...`** — `decor_error_bound` exceeds `tolerance * max(1, max |f|)`.
    - *Fix:* Narrow the interval, pass a larger `tolerance`, or switch methods.
- **`Clenshaw's intermediates reach ..., beyond the fixed-point range ...`** — Chebyshev coefficients are too large for the chosen interval and degree.
    - *Fix:* Narrow the interval or lower `degree`.
- **`Decor's sin takes no interval` / `clip applies to functions on an interval` / `Decor takes no degree`** — Decor's `sin`, `cos`, `tan`, and `cot` take any input (`inv` takes any admissible divisor), and Decor has no degree parameter.
    - *Fix:* Remove the unsupported argument, or use a polynomial method.
- **`the auto method picks the Chebyshev degree on field shares itself`** — `"auto"` chooses the field Chebyshev degree automatically from Decor's error bound.
    - *Fix:* Omit `degree`, or pass `method="chebyshev"`.
- **`the Taylor method takes no default interval`** — `"taylor"` requires an explicit interval well inside its convergence radius.
    - *Fix:* Pass an explicit `interval=(a, b)`.
- **`via_chebyshev (naive) ... exceeds the tolerance / powers or the sum reach / scaling to [-1, 1] errs`** — Naive power evaluation overflowed fixed-point range or exceeded error tolerance.
    - *Fix:* Lower `degree`, narrow `interval`, or use `"clenshaw"` (Chebyshev) or `"decor"` evaluation.
- **`via_decor: cannot run inside MPCEnv.delayed_truncation()`** — Division, square root, Decor, and Chebyshev cannot defer internal truncations.
    - *Fix:* Call them outside `with mpc.delayed_truncation():`.

*(Note: Out-of-range inputs with `clip=False` do not raise; they produce wrapped or extrapolated results. Pass `clip=True` if inputs can leave the interval. Chebyshev also does not reject intervals touching singularities like `log` on `(0, 8)`, though accuracy degrades near `0`.)*

### Results changed after an upgrade

Because the ring is now the default modulus, outputs match earlier versions within fixed-point tolerance rather than bit-for-bit, and some defaults select different methods. See [Upgrading from 0.1.6](../developers/release-notes.md#upgrading-from-016).
