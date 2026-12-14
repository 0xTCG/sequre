# Build from Source

!!! tip
    The [installer](../getting-started/installation.md) is usually all you need. Build from source to change Sequre
    itself, or for a platform that has no release archive.

This page describes how to compile Sequre and all its dependencies from source.

---

## Prerequisites

| Tool | Version | Notes |
|---|---|---|
| `clang` / `clang++` | C++20 support | GCC may work but is untested |
| `cmake` | ≥ 3.20 | |
| `ninja` | any | Build generator |
| `git` | any | |

## Overview

Sequre is a Codon compiler plugin. Building it from source requires building the full toolchain:

```
1. LLVM  (Codon's fork)
     ↓
2. Codon  (the compiler)
     ↓
3. Sequre  (Codon plugin — secure computation)
```

## Build instructions

### 1. Build LLVM

Sequre requires Codon's fork of LLVM. The Sequre source these steps build (step 3 clones the `develop` branch) pins LLVM-codon 20.1.7 and Codon v0.20.8, the versions its release build uses (`LLVM_VERSION` and `CODON_VERSION` in `.github/actions/build-manylinux/entrypoint.sh`), and the commands below check out the same versions. For another Sequre version, take them from its checkout:

```bash
git clone --depth 1 -b codon-20.1.7 https://github.com/exaloop/llvm-project codon-llvm
cd codon-llvm

cmake -S llvm -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_INCLUDE_TESTS=OFF \
    -DLLVM_ENABLE_RTTI=ON \
    -DLLVM_ENABLE_ZLIB=OFF \
    -DLLVM_ENABLE_TERMINFO=OFF \
    -DLLVM_TARGETS_TO_BUILD=all

cmake --build build
cmake --install build --prefix=$(pwd)/install
```

### 2. Build Codon

```bash
git clone --depth 1 -b v0.20.8 https://github.com/exaloop/codon.git
cd codon

cmake -S . -B build -G Ninja \
    -DLLVM_DIR="<llvm-path>/install/lib/cmake/llvm" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=clang \
    -DCMAKE_CXX_COMPILER=clang++

cmake --build build --config Release
cmake --install build --prefix=$(pwd)/install
```

Replace `<llvm-path>` with the absolute path to LLVM build directory from step 1.

### 3. Build Sequre

```bash
git clone -b develop https://github.com/0xTCG/sequre.git
cd sequre

cmake -S . -B build -G Ninja \
    -DLLVM_DIR="<llvm-path>/install/lib/cmake/llvm" \
    -DCODON_PATH="<codon-path>/install" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=clang \
    -DCMAKE_CXX_COMPILER=clang++

cmake --build build --config Release
cmake --install build --prefix="<codon-path>/install/lib/codon/plugins/sequre"
```

### 4. The launcher and the alignment shim

The release archives also carry the `sequre` launcher and the x86-64 alignment shim. Add them to the source build:

```bash
# The launcher
cc -O2 -o <codon-path>/install/bin/sequre sequre_launcher.c

# Linux x86_64: the alignment shim (see below)
scripts/apply_avx512_workaround.sh <codon-path>/install

<codon-path>/install/bin/sequre examples/addmul.codon --local
```

### Running `codon` directly

The `sequre` launcher sets flags and environment defaults that bare `codon` lacks:

- `--plugin=sequre` — loads Sequre's compiler plugin.
- `--disable-opt=core-pythonic-list-addition-opt` — preserves element-wise list `+` (otherwise Codon rewrites `l1 + l2 + l3` as concatenation).
- `-numerics=c` — selects C semantics for signed division and remainder (Codon's pre-0.20 default).
- The x86-64 alignment shim (Linux), the `Accelerate` framework (macOS), and `CODON_PYTHON`.

To invoke `codon` directly, pass the three compiler flags yourself (and preload the alignment shim on Linux x86-64):

```bash
# Linux x86_64 (omit LD_PRELOAD on other platforms)
LD_PRELOAD=<codon-path>/install/lib/sequre_align64.so \
  <codon-path>/install/bin/codon run -numerics=c --disable-opt=core-pythonic-list-addition-opt --plugin=sequre examples/addmul.codon --local
```

When building a binary on macOS, also link the `Accelerate` framework (Codon `0.20.8` does not link it automatically, causing undefined `_cblas_dgemm$NEWLAPACK$ILP64` errors when using NumPy linear algebra):

```bash
# macOS
<codon-path>/install/bin/codon build -numerics=c --disable-opt=core-pythonic-list-addition-opt --plugin=sequre \
  --linker-flags="-framework Accelerate" examples/addmul.codon -o addmul
```

---

## x86-64 alignment workaround (Linux x86_64)

On Linux x86-64 CPUs with AVX2 or AVX-512, Codon emits aligned vector moves for heap-resident SIMD vectors (tuples of vectors, struct fields, generator frames) while its GC only 16-byte-aligns allocations—causing `SIGSEGV` in Sequre's MHE/CKKS layer. Apply the alignment workaround after building (a no-op on other architectures):

```bash
# Run from the sequre repo root against your Codon install prefix
scripts/apply_avx512_workaround.sh <codon-path>/install
```

This builds `<codon-path>/install/lib/sequre_align64.so` and the `sequre` launcher:

- `sequre run` preloads the shim automatically; `sequre build` links it into the binary.
- If invoking `codon` directly, set `LD_PRELOAD` to the shim for `codon run` and pass `-l :sequre_align64.so` to `codon build`.

---

## Docker

The simplest reproducible build is via Docker — it builds Sequre against a pinned
Codon/LLVM toolchain (manylinux, for portable binaries):

```bash
scripts/install-via-docker.sh ~/.sequre
```

This uses `docker/local-build/` (Codon 0.20.8, LLVM-codon 20.1.7) and applies the
x86-64 alignment workaround automatically; it runs on Linux only (on macOS, use the installer). The CI release build in
`.github/actions/build-manylinux/` mirrors it. (The older `docker/sequre/` and
`docker/llvm/` images predate this toolchain and are unmaintained.)

---

## Verifying the build

Run the test suite from the repository root to confirm everything works (see [Tests and benchmarks](testing.md)):

```bash
<codon-path>/install/bin/sequre scripts/invoke.codon run-tests --local --all
```

With an installed release, the same command is `sequre scripts/invoke.codon run-tests --local --all`. It runs on the
default modulus, the ring; run it again with `--use-field` to cover the field's own protocols too.
