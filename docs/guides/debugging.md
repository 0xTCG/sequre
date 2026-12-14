# Debugging

Debugging a wrong result in a secure function is difficult because every intermediate value is secret-shared or encrypted. The `@debug` attribute checks those values automatically: for every statement in the function that computes a secure value, the compiler emits the same statement on plaintext copies and checks that the revealed secure result matches within tolerance. The report identifies the exact statement where the secure and plaintext runs diverge.

!!! danger "The checks reveal the function's values"
    The secure values of a function under `@debug` are revealed to all compute parties: its arguments, every value a check compares, and the values the checks read again from the secure run. Use `@debug` on test data only, and remove it (or run with `SEQURE_DEBUG=off`) before the function sees data that must stay private. Every party prints a warning the first time such a function runs with the checks on.

## A first run

`examples/debugging.codon` computes pairwise distances from a helper that is wrong on purpose, on secure values only:

```python title="examples/debugging.codon"
--8<-- "examples/debugging.codon:30:45"
```

```bash
sequre run examples/debugging.codon --local
```

```
CP1:  [debug] debugging.codon:39 l2: data (argument)   input
CP1:  [debug] debugging.codon:42 l2: halved            MISMATCH  max error 0.998 (16 of 16 values off; worst at [0, 3]: secure 1.49503, plaintext 0.497514)
CP1:  [debug] debugging.codon:43 l2: dot               ok        max error 2.87e-10
CP1:  [debug] debugging.codon:44 l2: distance          ok        max error 1.81e-10
```

The statement at line 42 is the wrong one. The two statements after it are fine: given the (wrong) `halved`, they compute what a plaintext run computes from it.

At the end of the run, one line per statement sums up every visit:

```
CP1:  [debug] summary (step mode): 3 statements checked (6 checks), 1 with mismatches, 0 not checked
CP1:  [debug]   statement                             visits     ok    off  max error
CP1:  [debug]   debugging.codon:39 l2: data (argument)     2      -      -  input
CP1:  [debug]   debugging.codon:42 l2: halved              2      0      2  0.998  first mismatch: max error 0.998 (...)
CP1:  [debug]   debugging.codon:43 l2: dot                 2      2      0  2.87e-10
CP1:  [debug]   debugging.codon:44 l2: distance            2      2      0  2.55e-05
```

`max error` is the largest absolute difference over all visits: a precision profile of the function. Here `distance` is within `2e-10` on Sharetensors and `3e-5` on MPUs (the second call of the example), which is the CKKS noise.

## Step and drift

The two modes differ in what the plaintext side of a comparison is computed from.

- **`step`** *(default)*: Checks every statement on its own. Its plaintext version starts from the secure run's current values at that statement, so a single wrong statement causes a single mismatch there. *(Exception: if the plaintext version has a different rank or type than the secure value, downstream statements that use it keep reporting; see [What is not checked](../api/debugger.md#what-is-not-checked).)*
- **`drift`**: Plaintext copies are never reset from the secure run. They follow a full plaintext execution from the function's arguments, showing how far the secure run has drifted by each statement. A bug appears at its statement and every statement that depends on it.

The example in drift mode:

```bash
SEQURE_DEBUG=drift sequre run examples/debugging.codon --local
```

```
CP1:  [debug] debugging.codon:42 l2: halved            MISMATCH  max error 0.922 (16 of 16 values off; ...)
CP1:  [debug] debugging.codon:43 l2: dot               MISMATCH  max error 4.71 (16 of 16 values off; ...)
CP1:  [debug] debugging.codon:44 l2: distance          MISMATCH  max error 0.823 (12 of 16 values off; ...)
```

Use step mode to find a wrong statement. Use drift mode when no single statement is wrong but the result still is:

- **Errors that add up:** Fixed-point truncation and CKKS noise over many statements appear as a `max error` that grows line by line, showing exactly where it crosses tolerance.
- **Hidden aliasing differences:** Step mode checks each statement's result, whereas a secure type and its plaintext counterpart may differ in whether an update mutates aliased variables (e.g., after `row = x[0]`, does `row += y` modify `x`?). In drift mode, that difference surfaces at the first statement reading `x`.

Drift starts at each `@debug` function's arguments (a nested `@debug` callee tracks its own drift). When a statement is `unchecked` (see [What is not checked](../api/debugger.md#what-is-not-checked)), the values it produces or mutates re-sync from the secure run individually, so any previously shared storage (`row = a[0]`) is no longer aliased and drift mode reports subsequent differences.

## What gets checked

- Assignments to variables that hold a secure value, wherever they are: in loops, branches and `try` blocks.
- Updates in place: `x[i] = v`, `x += v`.
- Calls made for their effect: after `normalize(mpc, x)`, `x` is compared.
- Returned expressions: `return a @ b`.

A call into another function counts as one step. To look inside the callee, put `@debug` on it too.

The function itself runs as written. No statement is moved or reordered, and with the checks off it does exactly
what it does without `@debug`.

## When a statement is `unchecked`

The plaintext version of a statement is the same statement, run on plaintext copies. It exists when the code is
written as [one algorithm for many types](../tutorials/one-algorithm-many-types.md). Where it does not exist, the
report says `unchecked` and gives the reason. The usual ones:

- The statement calls something that only secure types have, such as a protocol (`mpc.arithmetic...`) or
  `x.via_mpc(...)`.
- It works on an object with secure fields, such as `model.fit(mpc, X, y)`. Put `@debug` on the functions that work
  on the tensors instead.
- It is inside `mpc.delayed_truncation()`, a parallel loop or a comprehension.

An unchecked statement costs nothing: the statements after it are checked from the secure values.

One kind of mismatch is not a bug. A secure function that *approximates*, such as a nonlinear function evaluated by
a polynomial, differs from its exact plaintext version by the approximation error. If that error is above the
tolerance, raise the tolerance to the error you accept.

The [debugger reference](../api/debugger.md#what-is-not-checked) lists every reason and every caveat.

## Switches

Set these in the environment. Every party must run with the same mode; the parties compare it at start.

| Variable | Default | Effect |
|---|---|---|
| `SEQURE_DEBUG` | `step` | `step`, `drift` or `off`. With `off` no check runs and nothing is revealed |
| `SEQURE_DEBUG_TOLERANCE` | `1.5e-5` | Tolerance for secret-shared values |
| `SEQURE_DEBUG_HE_TOLERANCE` | `1e-3` | Tolerance for encrypted values |
| `SEQURE_DEBUG_VERBOSE` | off | `1`: print every check, not just the first of each statement |
| `SEQURE_DEBUG_STRICT` | off | `1`: stop the run at the first mismatch |

A value agrees when `|secure - plaintext| <= tolerance * (1 + |plaintext|)`.

## In your program

What the checks found is available as `mpc.debugger`, which makes `@debug` usable in tests:

```python
result = my_function(mpc, x)
assert mpc.debugger.mismatches == 0

for site in mpc.debugger.find("my_function"):      # the statements whose label contains the text
    print(site.label, site.visits, site.ok, site.mismatches, site.unchecked, site.max_error)

mpc.debugger.report()   # print the summary now
mpc.debugger.reset()    # forget the records
```
