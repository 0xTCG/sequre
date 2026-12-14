# Configuration

Sequre is configured in three places: environment variables read at startup, program command-line flags, and compile-time constants in the library source. Defaults suit most runs; every party in a run must use identical settings.

## Environment variables

### Parties and network

| Variable | Default | Description |
|---|---|---|
| `SEQURE_CP_IPS` | _(none)_ | Comma-separated IPv4 addresses of all parties, CP0 first (length sets party count) |
| `SEQURE_CP_COUNT` | `3` | Total party count including CP0 (ignored if `SEQURE_CP_IPS` is set) |

See [Network and ports](network.md).

### TLS

| Variable | Default | Description |
|---|---|---|
| `SEQURE_USE_TLS` | `1` | Set to `0` to disable TLS on TCP sockets (insecure; debugging only) |
| `SEQURE_CERT_DIR` | `certs` | Directory containing certificate files |
| `SEQURE_CA_CERT_FILE` | `ca.pem` | CA certificate filename |
| `SEQURE_PARTY_CERT_FILE` | `cp{pid}.pem` | Party certificate filename |
| `SEQURE_PARTY_KEY_FILE` | `cp{pid}-key.pem` | Party private key filename |
| `SEQURE_PARTY_CERT_NAME` | `cp{pid}` | Expected certificate DNS name / CN pattern |

See [TLS certificates](tls.md#settings).

### Libraries

| Variable | Default | Description |
|---|---|---|
| `SEQURE_OPENSSL_PATH` | _(auto-detected)_ | Path to OpenSSL `libssl` |
| `SEQURE_LIBCRYPTO_PATH` | _(auto-detected)_ | Path to OpenSSL `libcrypto` |

### Cryptography

| Variable | Default | Description |
|---|---|---|
| `SEQURE_SIGMA_SMUDGE` | `1024` | Standard deviation of collective-decryption smudging noise ($\ge 3.2$). Larger values hide more ciphertext noise at the cost of precision; see [Parameters and guarantees](../security/parameters.md#noise-and-masks-in-the-mhe-protocols). |

### The launcher

Read by the `sequre` command:

| Variable | Default | Description |
|---|---|---|
| `CODON_BIN` | _(none)_ | Path to the `codon` binary |
| `CODON_PYTHON` | _(auto-detected)_ | Path to Python shared library (`libpython`) for Python interop |
| `SEQURE_PLUGIN_PATH` | `<prefix>/lib/codon/plugins/sequre` | Path to Sequre's Codon plugin directory (must contain `plugin.toml`) |
| `SEQURE_ALIGN_SHIM` | `<prefix>/lib/sequre_align64.so` | Linux x86-64 alignment shim preloaded by `sequre run` / linked by `sequre build` |
| `SEQURE_NO_ALIGN_SHIM` | _(unset)_ | Set to `1` to disable preloading/linking the alignment shim |
| `SEQURE_LIBOMP_PATH` | _(auto-detected)_ | macOS path to `libomp.dylib` for `sequre build` |
| `SEQURE_TRACE_ARGS` | _(unset)_ | Set to `1` to print the exact `codon` command before running |
| `CODON_DEBUG` | `t` | Compiler progress output (`0` silences it) |

- **`CODON_BIN`:** If Codon finds a Sequre plugin beside the binary, in `CODON_PATH`, or under its own prefix, it uses that plugin's library (and the launcher warns).
- **`CODON_PYTHON`:** Auto-detected via `python3` for `sequre run` and `sequre build`. Built binaries that call Python require `CODON_PYTHON` in the runtime environment; see [Python interop](../guides/python-interop.md#what-it-needs).
- **`SEQURE_ALIGN_SHIM`:** Built binaries prefer a `sequre_align64.so` in Codon's `lib` directory if present (the launcher warns). See [Troubleshooting](troubleshooting.md#segmentation-fault-in-mhe-code-on-x86-64).

### Debugging

`SEQURE_DEBUG`, `SEQURE_DEBUG_TOLERANCE`, `SEQURE_DEBUG_HE_TOLERANCE`, `SEQURE_DEBUG_VERBOSE`, and `SEQURE_DEBUG_STRICT` control [`@debug`](../guides/debugging.md#switches) functions (and are ignored if no function carries `@debug`). See the [Debugger reference](../api/debugger.md#switches).

### The installer

`SEQURE_INSTALL_DIR`, `SEQURE_ARCHIVE`, `SEQURE_CODON_ARCHIVE`, and `SEQURE_UPDATE_PATH` configure the install script. See [Installer options](../getting-started/installation.md#installer-options).

## Program flags

`--local`, the party ID, `--skip-mhe-setup`, and `--use-field` are documented in [The `sequre` command](../getting-started/sequre-command.md#program-arguments).

## Compile-time constants

Compile-time constants live in `settings.codon` and `constants.codon` under `lib/codon/plugins/sequre/stdlib/sequre/` in your install directory. Edit the file and rebuild your program to change them:

- **Every party must build with the same values:** Parties verify share width, modulus, fixed-point parameters, party count, and `DEBUG` at startup and abort if any differ (base port and nonlinear defaults are not checked at startup).
- **Reapply after updates:** Re-running the installer replaces Sequre's directories and overwrites custom edits.

### Integer sizes

| Constant | Default | Description |
|---|---|---|
| `MPC_INT_SIZE` | `192` | Share integer bit width (`128`, `192`, or `256`) |
| `LATTISEQ_INT_SIZE` | `512` | Big-integer bit width for Lattiseq |

### MPC parameters

Derived from `MPC_INT_SIZE`:

| Constant | `128`-bit | `192`-bit *(default)* | `256`-bit |
|---|---|---|---|
| `MPC_MODULUS_BITS` | `127` | `174` | `251` |
| `MPC_NBIT_K` | `64` | `64` | `128` |
| `MPC_NBIT_F` | `32` | `32` | `64` |
| `MPC_NBIT_V` | `28` | `64` | `56` |

- **`MPC_FIELD_SIZE`:** Prime field $2^k - c$ where $k = \text{MPC\_MODULUS\_BITS}$ ($c = 1, 3, 9$ for 128-, 192-, and 256-bit shares; Mersenne prime at 128 bits only).
- **`MPC_RING_SIZE`:** Power-of-two ring $2^k$.
- **`MPC_NBIT_K`:** Total fixed-point bit width.
- **`MPC_NBIT_F`:** Fractional fixed-point bit width ($F = 32$ at 128/192 bits; $F = 64$ at 256 bits).
- **`MPC_NBIT_V`:** Statistical padding bits for truncation masks ($K + F + V$ bits, giving $\sim 2^{-V}$ hiding and $< 2^{-(V+1)}$ wrap-around error) and field normalizer masks. See [The MPC modulus and its statistical parameters](../security/parameters.md#the-mpc-modulus-and-its-statistical-parameters).

*(Because Decor evaluates terms in double precision ($2^{-52}$), raising $F$ from 32 to 64 improves Decor precision by 4–6 decimal digits rather than 9, and widens default intervals; see [Nonlinear precision](../api/nonlinear.md#precision).)*

### Nonlinear functions

| Constant | $F = 32$ | $F = 64$ | Description |
|---|---|---|---|
| `DECOR_INTERVAL_EXP` | `(-8, 8)` | `(-20, 20)` | Default interval for Decor `exp` |
| `DECOR_INTERVAL_SIGMOID` | `(-10, 10)` | `(-15, 15)` | Default interval for Decor `sigmoid` |
| `DECOR_INTERVAL_TANH` | `(-5, 5)` | `(-8, 8)` | Default interval for Decor `tanh` |
| `DECOR_INTERVAL_SINH` | `(-5, 5)` | `(-8, 8)` | Default interval for Decor `sinh` and `cosh` |
| `DECOR_TOLERANCE` | $2^{-12}$ | $2^{-28}$ | Max accepted Decor error bound relative to $\max(1, \max\lvert f\rvert)$ |
| `DECOR_DIV_DEFAULT_NITER` | `4` | `5` | Goldschmidt iterations in Decor division |
| `DECOR_DIV_DEFAULT_METHOD` | `"goldschmidt"` | `"goldschmidt"` | Decor inverse method: `"goldschmidt"` (49 rounds at $F=32$; 51 for `x/y`) or `"newton"` (55 rounds) |
| `DECOR_SIGMOID_COMBINER` | `"select"` | `"select"` | Decor `sigmoid`/`tanh` combiner: `"select"` (addition theorem + 1 div) or `"exp"` (`exp` + inverse) |
| `CHEBYSHEV_DEGREE` | `20` | `20` | Default Chebyshev degree |
| `NONLINEAR_FOURIER_DEGREE` | `16` | `16` | Default Fourier degree |
| `NONLINEAR_TAYLOR_DEGREE` | `8` | `8` | Default Taylor degree |
| `NONLINEAR_SOFTMAX_WIDTH` | `16` | `16` | `softmax` evaluates $e^z$ on $(-W, 0]$ and saturates below ($e^{-16} \approx 1.1 \times 10^{-7}$) |
| `LOSS_LOG_INTERVAL` | `(1e-4, 1)` | `(1e-4, 1)` | Cross-entropy log interval (`Sequential.compile(loss_interval=...)`) |
| `PACKING_SIZE` | `64` | `128` | Bits per register in bitwise (XOR) sharing (`= MPC_NBIT_K`) |

### Lattiseq

| Constant | Value | Description |
|---|---|---|
| `LATTISEQ_MAX_LOGN` | `17` | Maximum polynomial ring degree ($\log N$) |
| `LATTISEQ_ROTATION_KEYS_COUNT` | `64` | Direct rotation keys generated for steps $< 64$ (both signs) plus powers of two |
| `LATTISEQ_DEFAULT_SIGMA` | `3.2` | Gaussian error standard deviation |
| `LATTISEQ_SIGMA_SMUDGE` | `SEQURE_SIGMA_SMUDGE` (`1024`) | Smudging standard deviation for collective decryption shares |
| `MHE_MPC_SWITCH_LAMBDA` | `128` | Statistical security parameter for HE → MPC switching masks |
| `LATTISEQ_EXACT_INT_SIZE` | `256` (`512` if `MPC_INT_SIZE == 256`) | Integer bit width in `exact_encoder.codon` |

### Network

| Constant | Value | Description |
|---|---|---|
| `COMMUNICATION_PORT` | `9000` | Base TCP/socket port (see [Ports](network.md#ports)) |
| `NETWORK_DELAY_TIME` | `0` | Simulated delay in microseconds per `NETWORK_DELAY_THRESHOLD` bytes sent |
| `NETWORK_DELAY_THRESHOLD` | `5000000` | Byte interval for simulated network delay |

### Security toggles

| Constant | Default | Description |
|---|---|---|
| `USE_SECURE_PRG` | `True` | Use AES-256-CTR CSPRNG instead of SFMT |
| `DEBUG` | `False` | Enable caching and verbose logging (weakens privacy: Decor opens interval inputs to compute parties to warn on out-of-range values) |

TLS is controlled by the `SEQURE_USE_TLS` environment variable (see [TLS](#tls) above), not a compile-time constant.

!!! warning
    `SEQURE_USE_TLS=0`, `USE_SECURE_PRG = False`, and `DEBUG = True` each disable a security guarantee. Use them only for debugging, never on real data.
