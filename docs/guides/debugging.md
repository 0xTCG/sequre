# Debugging

A secure function that returns the wrong result gives little to go on: every intermediate value is secret-shared or encrypted. The `@debug` attribute makes those values comparable. For every statement of the function that computes a secure value, the compiler adds the same statement on plaintext copies of the secure variables, and a check that reveals the secure result and compares the two. The report names the statement where the secure run and the plaintext run part ways.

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

- **`step`** (the default): every statement is checked on its own. Its plaintext version starts from what the secure run holds when the statement runs, so one wrong statement gives one mismatch, at that statement. The exception is a plaintext version of another rank or type than the secure value: the statements that use it keep reporting (see [What is not checked](../api/debugger.md#what-is-not-checked)).
- **`drift`**: the plaintext copies are never corrected. They follow a plaintext run of the whole function from its arguments, and each check shows how far the secure run is from it by that statement. A bug shows at its statement and at every statement that depends on it.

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

- **Errors that add up.** Fixed-point truncation and CKKS noise over many statements show as a `max error` that grows from line to line, and the summary shows where it crosses the tolerance.
- **What a statement does to other variables.** Step mode checks a statement's result. A secure type and its plaintext type may differ in what an update does to *other* variables that share its storage (after `row = x[0]`, does `row += y` change `x`?). Such a difference is not in the result of any single statement; in drift mode it shows at the first statement that reads the other variable.

Drift is measured from the function's arguments: a `@debug` function called by another starts its own count. Where the debugger cannot follow a statement (see [What is not checked](../api/debugger.md#what-is-not-checked)), the values that statement produces or may have changed start again from the secure run, in drift mode too. Each copy starts again on its own: copies that shared storage (`row = a[0]`) no longer do, so a later update through one name is not seen through the other, and drift mode reports the difference.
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
