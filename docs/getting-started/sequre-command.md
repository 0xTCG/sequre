# The `sequre` command

`sequre` compiles and runs Sequre programs. It wraps the Codon compiler, so every Codon flag works too.

```
sequre [run|build] [codon-flags] <file.codon> [program-args]
```

## `sequre run`

Compiles a program and runs it at once. `run` is the default, so both lines do the same:

```bash
sequre run first.codon --local
sequre first.codon --local
```

What comes **before** the file goes to the compiler; what comes **after** it goes to your program:

```bash
sequre run -release first.codon --local --skip-mhe-setup
#          ^ compiler        ^ program
```

## `sequre build`

Compiles a program to a binary that you run directly:

```bash
sequre build -release first.codon -o first
./first --local --skip-mhe-setup
```

A binary starts at once; `sequre run` compiles the program on every start. Build when you run a program more than
once, and for [distributed runs](../tutorials/running-across-machines.md).

Building links the binary with `g++`, which must be on your `PATH`; see
[What you need](installation.md#what-you-need).

## Debug and release

Sequre compiles in debug mode unless told otherwise. Debug builds give a full backtrace when something fails and run
much slower. Pass `-release` for benchmarks and real workloads:

```bash
sequre run -release my_protocol.codon --local
sequre build -release my_protocol.codon -o my_protocol
```

## Program arguments

A program with a [`@main`](../api/decorators.md#main) entry point reads these from its command line:

| Argument | Effect |
|---|---|
| `--local` | Run all parties on this machine |
| *party ID* (`0`, `1`, `2`, ...) | Run as that party of a distributed run. Without a party ID the run is local |
| `--skip-mhe-setup` | Skip the generation of the encryption keys. For programs that use `Sharetensor` only |
| `--use-field` | Share secrets over the prime field instead of the default ring. Pass it at every party or at none. See [Ring or field](../security/parameters.md#ring-or-field) |
| `-h`, `--help` | Print the program flags and exit |

```bash
sequre run my_protocol.codon --local        # local run
sequre run my_protocol.codon 1              # distributed run, as CP1
./my_protocol 1 --use-field                 # the same from a binary, on the field
```

Flags the runtime does not know are left for your program, so a misspelt flag is not an error. Each party prints
the modulus it runs on at start (`CP1: MPC initialized on the ring 2^174`).

## Where a binary runs

A built binary runs without the `sequre` command, but not without Sequre. The machine that runs it needs:

- **Sequre installed at the same path** as on the machine that built it (`~/.sequre` by default, so also the same
  user name). The binary refers to Codon's runtime, and on x86-64 Linux to Sequre's alignment shim, by absolute path.
  To use another path, set `LD_LIBRARY_PATH` (`DYLD_LIBRARY_PATH` on macOS) to the install's `lib` and `lib/codon`
  directories.
- **OpenSSL 3**, as for `sequre run`.
- **`CODON_PYTHON`**, only if the program calls Python. See [Python interop](../guides/python-interop.md).
- The same operating system and processor type as the build machine.

## Local runs and the working directory

A local run connects its parties through socket files named `sock.<port>` in the working directory and removes them
once the parties are connected. Two local runs in the same directory at the same time would share those files, so
start concurrent runs in different directories.

## Useful environment variables

| Variable | Effect |
|---|---|
| `CODON_DEBUG=0` | Hide the compilation progress lines |
| `SEQURE_TRACE_ARGS=1` | Print the exact `codon` command the launcher runs |
| `SEQURE_CP_COUNT` | Number of parties in a local run, dealer included (default 3) |

[Configuration](../deployment/configuration.md) lists every variable. `sequre --help` prints the launcher's own help,
and `codon run --help` the compiler's flags.

## Running `codon` directly

`sequre` adds the Sequre plugin and a few compiler settings that a bare `codon` command lacks.
[Build from source](../developers/build-from-source.md#running-codon-directly) lists them.
