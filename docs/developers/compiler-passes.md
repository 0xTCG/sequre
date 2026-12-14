# Compiler passes

Sequre is a plugin of the Codon compiler. It adds passes over Codon's intermediate representation (IR) that turn
ordinary operators into secure protocols. This page describes those passes and where their code lives.

## Where the plugin sits

```mermaid
flowchart LR
    A["Source<br/>program and Sequre's library"] --> B["Codon<br/>parse, type-check"]
    B --> C["IR passes<br/>Codon's, with Sequre's among them"]
    C --> D["LLVM<br/>native code"]
```

Sequre's library, everything under `stdlib/sequre/`, is Codon source that is compiled together with your program.
The plugin itself is C++, in `ir/`, built into `libsequre.so`. The `sequre` command hands it to `codon` with
`--plugin`.

## The passes

The plugin registers three passes. They run on the typed IR, before Codon lowers parallel loops, in this order:

| Pass | Key | Works on | What it does |
|---|---|---|---|
| Debugger | `sequre-debugger` | Functions marked `@debug` | Adds a plaintext copy of every statement that computes a secure value, and a check that compares the two |
| MHE optimizations | `sequre-mhe-opt` | Functions that ask for it | Optimizations of encrypted expressions. Their interface is not documented yet |
| Expressiveness | `sequre-expressiveness-transformation` | Functions marked `@sequre` | Rewrites operators on secure types into protocol calls |

The pass keys are what Codon prints in its compilation timings (`[T] ir pass : sequre-...`).

## The expressiveness pass

This is the pass that makes `a * b` secure on shares and ciphertexts. In every function marked `@sequre`, it takes
each operator call whose result is a `Sharetensor` or a `Ciphertensor` and replaces it with a call of a method of
`Internal`, in `stdlib/sequre/types/internal.codon`, that takes `mpc` as an extra argument:

| Operator | Becomes |
|---|---|
| `+`, `-` | `Internal.secure_add`, `secure_sub` |
| `*`, `@`, `**` | `secure_mul`, `secure_matmul`, `secure_pow` |
| `/` | `secure_div` (and `secure_sqrt_inv` for `x / sqrt(y)`) |
| `>`, `<`, `==`, `!=` | `secure_gt`, `secure_lt`, `secure_eq`, `secure_ne` |
| `a[i]`, `a[i] = v` on a `Ciphertensor` | `secure_getitem`, `secure_setitem` |

Each `secure_*` method picks the MPC or the MHE implementation from the types of its operands.

Operations outside that set are unchanged:

- **Plaintext operations** stay as written.
- **`MPU`, `MPP` and `MPA`** implement the operators themselves, as ordinary methods in the library. Only
  `x / sqrt(y)` is rewritten for them.
- **On a `Sharetensor`**, indexing, a product with a plain integer and a power with a non-integer exponent are not
  rewritten: the type's own methods handle them.

Together this is why one `@sequre` function serves every type: each operator ends up at the code that fits the
values it meets.

The pass needs to know which value is the `mpc` environment, which is why secure functions take it as their first
argument.

## The debugger pass

For a function marked `@debug`, this pass follows every statement that produces a secure value with the same
statement on plaintext copies of the secure variables, and a call that reveals the secure result and compares it.
It runs before the expressiveness pass, so that it sees the statements as you wrote them, and it compiles the
plaintext versions of the functions the statement calls. The [debugger reference](../api/debugger.md) describes what
it can and cannot follow.

## Compiler settings the launcher adds

`sequre` passes three settings to `codon` that Sequre's library relies on:

- `--plugin=` with the plugin's directory loads the plugin.
- `--disable-opt=core-pythonic-list-addition-opt` keeps Codon from rewriting `l1 + l2 + l3` as a concatenation:
  in a Sequre program `+` on lists is element-wise.
- `-numerics=c` selects C semantics for integer division and remainder, unless you pass a `-numerics` flag yourself.

## Working on the plugin

- The passes are in `ir/`: `expr.cpp` (expressiveness), `mhe.cpp` (MHE optimizations), `debugger.cpp`, with shared
  helpers in `ir/helpers/` and analyses in `ir/analysis/`.
- A change to `ir/` needs the plugin rebuilt and installed; see [Build from source](build-from-source.md).
- A change to `stdlib/sequre/` takes effect at the next compilation of a program, once it is in the install:
  `cmake --install` copies the library there.
- `sequre run scripts/invoke.codon run-tests --local --ir-passes --debugger` runs the tests of the passes; see
  [Tests and benchmarks](testing.md).
