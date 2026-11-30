# Configuration

Sequre is configured in three places: environment variables read when a program starts, flags on the program's
command line, and constants compiled into the program. Defaults suit most runs; every party of a run must use the
same values.

## Environment variables

### Parties and network


| Variable | Default | Description |
|---|---|---|
| `SEQURE_CP_IPS` | _(none)_ | Comma-separated IPv4 addresses of all parties, the dealer's first. Their number sets the number of parties |
| `SEQURE_CP_COUNT` | `3` | Number of parties, the trusted dealer included. Ignored if `SEQURE_CP_IPS` is set |

See [Network and ports](network.md).

### TLS

| Variable | Default | Description |
|---|---|---|
| `SEQURE_USE_TLS` | `1` | `0` turns TLS off on the parties' TCP connections (insecure; debugging only). Read when the program starts |
| `SEQURE_CERT_DIR`, `SEQURE_CA_CERT_FILE`, `SEQURE_PARTY_CERT_FILE`, `SEQURE_PARTY_KEY_FILE`, `SEQURE_PARTY_CERT_NAME` | `certs`, `ca.pem`, `cp{pid}.pem`, `cp{pid}-key.pem`, `cp{pid}` | Where the certificates are and what they must name. See [TLS certificates](tls.md#settings) |

### Libraries

| Variable | Default | Description |
|---|---|---|
| `SEQURE_OPENSSL_PATH` | _(auto-detected)_ | Path to OpenSSL `libssl` |
| `SEQURE_LIBCRYPTO_PATH` | _(auto-detected)_ | Path to OpenSSL `libcrypto` |

### Cryptography

| Variable | Default | Description |
|---|---|---|
| `SEQURE_SIGMA_SMUDGE` | `1024` | Standard deviation of the noise each party adds to its share of a collective decryption (at least 3.2). Larger values hide more of the ciphertext noise at the cost of precision; see [Parameters and guarantees](../security/parameters.md#noise-and-masks-in-the-mhe-protocols). |

### The launcher

Read by the `sequre` command.

| Variable | Default | Description |
|---|---|---|
| `CODON_BIN` | _(none)_ | Path to the `codon` binary the launcher uses. Codon also loads a Sequre plugin that it finds beside the program, in `CODON_PATH` or under its own prefix, and then uses that plugin's library; the launcher warns of each |
| `CODON_PYTHON` | _(detected by the launcher)_ | Path to the Python shared library, for Python interop. The launcher detects it through `python3` for `sequre run` and `sequre build`; a built binary that uses Python needs it set (see [libpython](../guides/python-interop.md#what-it-needs)). |
| `SEQURE_PLUGIN_PATH` | `<prefix>/lib/codon/plugins/sequre` | The Sequre plugin directory the launcher passes to `codon` (must hold `plugin.toml`) |
| `SEQURE_ALIGN_SHIM` | `<prefix>/lib/sequre_align64.so` | x86-64 Linux: the alignment shim the launcher preloads for `sequre run` and links into the binaries of `sequre build` (see [Segmentation fault in MHE code](troubleshooting.md#segmentation-fault-in-mhe-code-on-x86-64)). A built binary loads a file of the same name in codon's `lib` directory instead, if there is one (the launcher warns). |
| `SEQURE_NO_ALIGN_SHIM` | _(unset)_ | `1`: the launcher neither preloads nor links the alignment shim |
| `SEQURE_LIBOMP_PATH` | _(auto-detected)_ | macOS: path to `libomp.dylib` for `sequre build` |
| `SEQURE_TRACE_ARGS` | _(unset)_ | `1`: print the exact `codon` command before it runs |
| `CODON_DEBUG` | `t` | Compilation progress output. `0` silences it |

### Debugging

`SEQURE_DEBUG`, `SEQURE_DEBUG_TOLERANCE`, `SEQURE_DEBUG_HE_TOLERANCE`, `SEQURE_DEBUG_VERBOSE` and
`SEQURE_DEBUG_STRICT` control the checks of [`@debug`](../guides/debugging.md#switches) functions. Programs without
such a function ignore them. The [debugger reference](../api/debugger.md#switches) describes each.

### The installer

`SEQURE_INSTALL_DIR`, `SEQURE_ARCHIVE`, `SEQURE_CODON_ARCHIVE` and `SEQURE_UPDATE_PATH` are read by the install
script. See [Installation](../getting-started/installation.md#installer-options).

## Program flags

`--local`, the party ID, `--skip-mhe-setup` and `--use-field` are described with
[the `sequre` command](../getting-started/sequre-command.md#program-arguments).

## Compile-time constants

These are constants in the library source, in `settings.codon` and `constants.codon` under
`lib/codon/plugins/sequre/stdlib/sequre/` of your install. A program picks them up when it is compiled.

To change one, edit the file and rebuild your program. Two cautions:

- **Every party must build with the same values.** When they connect, the parties compare the share width, the
  modulus, the fixed-point parameters, the number of parties and the `DEBUG` toggle, and stop if any differs. Other
  constants, such as the base port and the nonlinear defaults, are not compared.
- **An update replaces the directory.** Reapply your changes after you run the installer again.

### Integer sizes


| Constant | Default | Description |
|---|---|---|
| `MPC_INT_SIZE` | `192` | Bit width for MPC integers. Options: `128`, `192`, `256`. |
| `LATTISEQ_INT_SIZE` | `512` | Bit width for Lattiseq big integers |

### MPC parameters

Derived from `MPC_INT_SIZE`:

| Constant | 128-bit | 192-bit | 256-bit |
|---|---|---|---|
| `MPC_MODULUS_BITS` | 127 | 174 | 251 |
| `MPC_NBIT_K` | 64 | 64 | 128 |
| `MPC_NBIT_F` | 32 | 32 | 64 |
| `MPC_NBIT_V` | 28 | 64 | 56 |

- **`MPC_FIELD_SIZE`**: The prime field $2^k - c$ where $k$ = `MPC_MODULUS_BITS` ($c$ = 1, 3, 9 with 128-, 192- and 256-bit shares; a Mersenne prime at 128 bits only)
- **`MPC_RING_SIZE`**: Power-of-two ring $2^k$
- **`MPC_NBIT_K`**: The total bit-width in fixed-point representation
- **`MPC_NBIT_F`**: The fractional bit-width in fixed-point representation
- **`MPC_NBIT_V`**: The statistical padding of the fixed-point truncation's mask, on both moduli: the dealer's mask has $K + F + V$ bits, so an opened truncation hides its input to about $2^{-V}$ and fails with probability below $2^{-(V + 1)}$ per element (see [Parameters and guarantees](../security/parameters.md#the-mpc-modulus-and-its-statistical-parameters)); the field's normalizer pads its mask by $V$ bits too

`MPC_INT_SIZE` sets the fixed-point precision: F = 32 fractional bits at 128 and 192 bits, F = 64 at 256 bits. Decor's
nonlinear functions compute the function itself, so their error comes from the fixed-point encodings ($2^{-F}$) and,
at F = 64, from the plaintext evaluations of their terms in double precision ($2^{-52}$ of their size), which then
dominate: the 256-bit build gains about 4 to 6 decimal digits, and its default intervals are wider (see
[Nonlinear functions](../api/nonlinear.md#precision)).

### Nonlinear functions

| Constant | F = 32 | F = 64 | Description |
|---|---|---|---|
| `DECOR_INTERVAL_EXP` | (−8, 8) | (−20, 20) | Decor exp's default interval |
| `DECOR_INTERVAL_SIGMOID` | (−10, 10) | (−15, 15) | Decor sigmoid's default interval |
| `DECOR_INTERVAL_TANH` | (−5, 5) | (−8, 8) | Decor tanh's default interval |
| `DECOR_INTERVAL_SINH` | (−5, 5) | (−8, 8) | Decor sinh's and cosh's default interval |
| `DECOR_TOLERANCE` | $2^{-12}$ | $2^{-28}$ | Admissibility: the largest accepted error bound, relative to $\max(1, \max \lvert f \rvert)$ on the interval |
| `DECOR_DIV_DEFAULT_NITER` | 4 | 5 | Goldschmidt iterations of Decor's division |
| `DECOR_DIV_DEFAULT_METHOD` | `"goldschmidt"` | | Decor's inverse: `"goldschmidt"` (49 rounds at F = 32; a division x / y adds the product with x and its truncation: 51) or `"newton"` (55) |
| `DECOR_SIGMOID_COMBINER` | `"select"` | | Decor's sigmoid and tanh: the addition theorem with one division (`"select"`), or exp and an inverse (`"exp"`) |
| `CHEBYSHEV_DEGREE` | 20 | | Default degree of the Chebyshev method |
| `NONLINEAR_FOURIER_DEGREE` | 16 | | Default degree of the Fourier method |
| `NONLINEAR_TAYLOR_DEGREE` | 8 | | Default degree of the Taylor method |
| `NONLINEAR_SOFTMAX_WIDTH` | 16 | | softmax evaluates $e^z$ on $(-W, 0]$ and saturates below ($e^{-16} \approx 1.1 \times 10^{-7}$) |
| `LOSS_LOG_INTERVAL` | (1e-4, 1) | | The cross-entropies' log interval (`Sequential.compile(loss_interval=...)`) |
| `PACKING_SIZE` | 64 | 128 | Bits per register in bitwise (XOR) sharing (= `MPC_NBIT_K`) |

### Lattiseq

| Constant | Value | Description |
|---|---|---|
| `LATTISEQ_MAX_LOGN` | 17 | Maximum polynomial ring degree ($\log N$) |
| `LATTISEQ_ROTATION_KEYS_COUNT` | 64 | Rotation steps below this value get a key of their own, in both directions, as does every power of two. Other rotations are composed from these |
| `LATTISEQ_DEFAULT_SIGMA` | 3.2 | Gaussian error distribution standard deviation |
| `LATTISEQ_SIGMA_SMUDGE` | `SEQURE_SIGMA_SMUDGE` (1024) | Noise standard deviation of collective-decryption shares |
| `MHE_MPC_SWITCH_LAMBDA` | 128 | Statistical security parameter of the HE → MPC switch masks |
| `LATTISEQ_EXACT_INT_SIZE` | 256 (512 if `MPC_INT_SIZE` is 256) | Integer width of the exact encoder (`exact_encoder.codon`) |

### Network

| Constant | Value | Description |
|---|---|---|
| `COMMUNICATION_PORT` | 9000 | Base port of the parties' connections. See [Network and ports](network.md#ports) |
| `NETWORK_DELAY_TIME` | 0 | Simulated network delay, in microseconds per `NETWORK_DELAY_THRESHOLD` bytes sent |
| `NETWORK_DELAY_THRESHOLD` | 5000000 | Bytes per unit of simulated delay |

### Security toggles

| Constant | Default | Description |
|---|---|---|
| `USE_SECURE_PRG` | `True` | Use AES-256-CTR CSPRNG instead of SFMT |
| `DEBUG` | `False` | Debug mode: caching and verbose output. It also weakens privacy: Decor's functions on an interval then open their inputs to the compute parties, to warn about values outside it |

TLS is switched by the `SEQURE_USE_TLS` environment variable (see [TLS](#tls) above), not by a constant.

!!! warning
    `SEQURE_USE_TLS=0`, `USE_SECURE_PRG = False` and `DEBUG = True` each give up a security feature. Use them for
    debugging only, never with real data.
