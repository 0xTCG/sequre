# Debugger

_Defined in `stdlib/sequre/debugger.codon` and the compiler's debugger pass_

`@debug` checks a secure function statement by statement against a plaintext copy. See the [Debugging guide](../guides/debugging.md) for a walkthrough; this page is the reference for the report, checks, limitations, and switches.

!!! danger "Do not use `@debug` on real data"
    `@debug` reveals every checked secure value to all compute parties. Use it on test data only.

## The report

Each report line shows the file, line number, function name, target label, and verdict.

### Statement labels

| Label | Source statement |
|---|---|
| `x` | `x = ...` (or `x += ...` on a type without in-place updates) |
| `p, q` | `p, q = f(...)` |
| `x[...] =`, `x +=` | In-place update |
| `x (after f())` | `f(mpc, x)` called for its side effect on `x` |
| `xs.append()` | `xs.append(f(...))` (checks the appended value) |
| `return` | `return <expression>` |
| `x (argument)`, `x (loop variable)`, `G (global)`, `model.w`, `rand() (...)` | Secure values entering the function |

### Verdicts

| Verdict | Meaning |
|---|---|
| `ok` | Revealed secure value matches the plaintext copy within tolerance |
| `MISMATCH` | Difference exceeds tolerance; prints max error, mismatch count, and worst element |
| `unchecked (reason)` | No plaintext version exists or it raised an exception; later steps reset from the secure value |
| `input` | Value enters from outside (argument, encryption, raw protocol, `rand`, global, object field, iterator); nothing to compare |

A statement prints only its first `ok` and first few `MISMATCH` lines so loops stay readable, while the summary counts every visit (`SEQURE_DEBUG_VERBOSE=1` prints all checks). In local runs CP1 prints the report; in distributed runs every compute party prints it. CP0 holds no data and runs no checks.

## What is checked

- **Assignments** to variables holding secure values (`Sharetensor`, `Ciphertensor`, `MPP`, `MPA`, `MPU`, and tuples or lists of them) across loops, branches, and `try` blocks.
- **In-place updates:** `x[i] = v`, `x += v`, `xs[i][j] = v`.
- **Side-effect calls:** `normalize(mpc, x)` compares `x` afterward (`x (after normalize())`).
- **Return expressions:** `return a @ b`.

Calls into other functions are checked as a single step unless you add `@debug` to the callee too (a callee's plaintext pass is never instrumented, preventing duplicate output). Pure aliasing/packing statements (`y = x`, `row = xs[i]`, `pair = (a, b)`, `xs.append(a)`) and `del x` compute nothing and are skipped.

Your function executes in the exact original order, and with `SEQURE_DEBUG=off` behaves identically to an undecorated function. With checks enabled, the only possible side effect is a callee mutating global or hidden public state (see [Callees that mutate hidden state](#key-considerations)).

## What is not checked

For each statement, the compiler builds a plaintext version using plaintext copies (`ndarray`, or `float` for 1-element encrypted tensors; variables assigned across multiple branches/loops hold the `reveal` array type). This works whenever the code is written as [one algorithm for many secure types](../tutorials/one-algorithm-many-types.md). Where it cannot, the report marks the statement `unchecked` with a reason:

### Why a statement may be `unchecked`

- **`f() has no plaintext version here: ...`:** `f` does not compile for plaintext inputs (e.g., raw `mpc.arithmetic.*`, `x.via_mpc(...)`, or a type-specific `compile_error`).
- **`its plaintext version raised ...`:** Compiled, then raised at runtime. `PlaintextVersionCommunicates` means the plaintext copy attempted network I/O, `sync_parties()`, or a shared PRG stream (which cannot run without CP0).
- **`it uses h / its value is of a type the debugger keeps no plaintext copy of`:** Objects containing secure fields (e.g., `LinReg`, dictionaries, `Optional`). Statements like `model.fit(...)` are `unchecked`, while reading `w = model.w` enters as an `input`. Put `@debug` on tensor-level functions instead.
- **`it changes model.w / G, a global / its secure arguments are not variables of this function`:** Side-effect calls mutating an object field, global, or non-variable expression. In `step` mode, aliased variables refresh from the secure run on next use.
- **`it gives a callee the public object s, which the debugger cannot copy ...`:** Public arguments must be deep-copied before running the plaintext callee. Built-in collections (`ndarray`, `list`, `tuple`, `dict`, `set`) copy automatically; custom classes need `__deepcopy__`.
- **`an expression with a loop or a branch inside (a comprehension)`:** Rewrite the comprehension as a `for` loop to check its statements.
- **`the statements of a loop that runs in parallel are not followed`:** `@par` loops are left intact and represented by one summary line because checks reveal sequentially.
- **`inside mpc.delayed_truncation() fixed-point values are not at their scale ...`:** `Sharetensor` products keep scale $2^{2F}$ inside `delayed_truncation()`, so `Sharetensor` statements are skipped there and checking resumes after `.itrunc(mpc)` (itself unchecked).
- **`its plaintext version has another shape (...): a Ciphertensor that holds a vector ...`:** `Ciphertensor` reveals vectors as `1 × n` matrices, so vector indexing differs and is skipped (`MPU` preserves rank).

An `unchecked` statement does not affect the rest of the function; subsequent statements resume from the secure values.

### Key considerations

- **Approximations:** Polynomial nonlinear approximations or iterative inverses differ from exact plaintext functions by their approximation error. Raise the tolerance if that difference is expected.
- **Shares represent numbers, not modular integers:** `Sharetensor`s compare as fixed-point values or signed integers (with public tensors compared per party). Code inspecting raw modular shares or bit decompositions has no plaintext equivalent.
- **Shape and rank mismatches:** If a plaintext version produces the same element count in another shape (e.g., row vs. column), that statement is reported and subsequent checks reset from the secure value. If it produces a different *rank*, downstream statements using it are also reported because the plaintext copy retains plaintext rank.
- **Plaintext side effects and double printing:** The plaintext version executes at every compute party (not CP0) after each statement. A callee that prints will print twice; public arguments are deep-copied so mutations happen once.
- **Randomness:** Draws inside `mpc.randomness.global_stream()` replay identically in the plaintext version. `x.rand(...)` methods enter as `input`s. Custom functions drawing from private streams will diverge and report a `MISMATCH` unless wrapped in `global_stream()`.
- **Callees that mutate hidden state:** If a callee modifies a global or unpassed object, the plaintext version runs that mutation a second time at compute parties only (not CP0), which can skew step counters or desynchronize protocol choices. Similarly, mutating a hidden secure global leaves plaintext copies stale. Pass mutable state explicitly as arguments, or keep such callees outside `@debug`.
- **Underflow near zero:** Values smaller than fixed-point resolution (e.g., `(x * 1e-6) ** 2`) become `0` in the secure run and pass `step` mode, while `drift` mode reveals accumulated loss if scaled back up. Plaintext calls at domain boundaries can also produce `nan` on noisy secure reveals (e.g., `sqrt(-1e-10)`).
- **In-place mutation alongside a return value:** `y = f(mpc, x)` checks `y`, not `x`. Write `f(mpc, x)` as a standalone statement if you want `x` checked directly.

## Switches

Environment variables are read at startup and stored on `mpc.debugger`.

| Environment variable | `mpc.debugger` | Default | Meaning |
|---|---|---|---|
| `SEQURE_DEBUG` | `set_mode(...)`, `mode` | `step` | `step` (`on`/`yes`/`true`/`1`), `drift`, or `off` (`no`/`false`/`0`) |
| `SEQURE_DEBUG_TOLERANCE` | `tolerance` | $2^{-F/2}$ (`1.5e-5` at $F=32$) | Tolerance for `Sharetensor` |
| `SEQURE_DEBUG_HE_TOLERANCE` | `he_tolerance` | `1e-3` | Tolerance for `Ciphertensor`, `MPP`, `MPA`, `MPU` |
| `SEQURE_DEBUG_VERBOSE` | `verbose` | `False` | Print every check instead of summarizing |
| `SEQURE_DEBUG_STRICT` | `strict` | `False` | Raise `AssertionError` on the first mismatch |

- **Agreement formula:** A value agrees when $\lvert \text{secure} - \text{plaintext} \rvert \le \text{tolerance} \times (1 + \lvert \text{plaintext} \rvert)$. Tolerances must be finite and non-negative (invalid values stop the run at startup). Public floats alongside secure values (e.g., `return w, loss`) use the larger of the two tolerances; public ints and bools must match exactly.
- **Consistency across parties:** Every party compares its debug mode at startup and stops if any differ. Only update `mpc.debugger` where all parties execute the same branch. Mode changes take effect on the next call to a `@debug` function.
- **Strict mode errors:** `SEQURE_DEBUG_STRICT` raises at compute parties only (not CP0) and is intended to abort the run; catching it leaves CP0 out of sync.

### Inspecting results in code

```python
result = my_function(mpc, x)
assert mpc.debugger.mismatches == 0

for site in mpc.debugger.find("my_function"):      # filter statements by label substring
    print(site.label, site.visits, site.ok, site.mismatches, site.unchecked, site.max_error)
    print(site.note)      # first mismatch details
    print(site.reason)    # unchecked reason

mpc.debugger.report()   # print summary immediately
mpc.debugger.reset()    # clear recorded sites
```

## Notes

- `@debug` pairs with `@sequre` and requires `mpc` as the first argument (`from sequre import debug`).
- Calling a `@debug` function with only plaintext arguments skips instrumentation.
- Calls inside `@par` loops run without checks (noted once in the report).
- Decorating a generator (`yield`) is a compile-time error.
- `mpc.stats` excludes overhead from `@debug` checks.
- Each check performs a `reveal`, and in `step` mode refreshes modified variables (or whole lists of secure values) after in-place updates or calls.
- Compilation takes a few extra seconds to generate plaintext versions. Checks work in both debug and `-release` builds (loops over `enumerate(...)` report their loop variable in debug builds only).
- Programs with no `@debug` functions ignore all debug environment variables.
