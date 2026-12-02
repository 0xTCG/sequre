# Debugger

_Defined in `stdlib/sequre/debugger.codon` and the compiler's debugger pass_

The `@debug` attribute checks a secure function against its plaintext self, statement by statement. The guide
[Debugging](../guides/debugging.md) introduces it; this page is the reference for its report, its limits and its
switches.

!!! danger
    The checks reveal the function's secure values to all compute parties. Use `@debug` on test data only.

## The report

Each line is one statement: its file and line, its function, and what it leaves:

| Label | Statement |
|---|---|
| `x` | `x = ...` (also `x += ...` on a type that has no update in place: it is the assignment `x = x + ...`) |
| `p, q` | `p, q = f(...)` |
| `x[...] =`, `x +=` | an update in place |
| `x (after f())` | `f(mpc, x)`, a call made for what it does to `x` |
| `xs.append()` | `xs.append(f(...))`: the value that is appended |
| `return` | `return <expression>` |
| `x (argument)`, `x (loop variable)`, `G (global)`, `model.w`, `rand() (a value made in this statement)` | values that enter the function |

| Verdict | Meaning |
|---|---|
| `ok` | The revealed secure value agrees with the plaintext one, within the tolerance. |
| `MISMATCH` | It does not. The line gives the largest error, how many values are off, and the worst one (for a tuple, in which item). |
| `unchecked (reason)` | The statement has no plaintext version, or its plaintext version raised an exception. Nothing was compared. The statements after it are checked from the secure value. |
| `input` | A secure value that enters the function: an argument, an encryption, the result of a protocol call on raw shares, a secret random draw (`x.rand(...)`), a global or a field of an object, the variable of a loop over an iterator. There is nothing to compare it with. |

A statement prints its first passing check and its first few mismatches; a loop does not fill the screen. The summary counts every visit. `SEQURE_DEBUG_VERBOSE=1` prints every check.

In a local run one compute party (CP1) prints the report; in a distributed run every compute party does. The trusted dealer (CP0) holds no values and runs no check.

## What is checked

- **Assignments** to variables that hold a secure value (`Sharetensor`, `Ciphertensor`, `MPP`, `MPA`, `MPU`, and tuples and lists of them), anywhere in the function: in loops, in branches, in `try` blocks.
- **Updates in place**: `x[i] = v`, `x += v`, `xs[i][j] = v`.
- **Calls made for their effect**: after `normalize(mpc, x)`, each secure variable the call was given is compared (`x (after normalize())`).
- **Returned expressions**: `return a @ b`.

A call into another function is one step: `q, r = qr_fact_square(mpc, a)` is compared as a whole, against the same function run on the plaintext copies. To look inside the callee, put `@debug` on it too. The plaintext run of a callee is never instrumented, so nothing is reported twice.

Statements that only name or pack values (`y = x`, `row = xs[i]`, `pair = (a, b)`, `xs.append(a)`) compute nothing and are not checked, and neither is `del x`.

The function itself runs as written: no statement is moved and nothing in it is evaluated in another order, and with `SEQURE_DEBUG=off` it does what it does without `@debug`. With the checks on it computes what it computes without them, with one exception: a callee that changes public state it is not given (see [Callees that change what they are not given](#what-is-not-checked)).

## What is not checked

The plaintext version of a statement is the statement itself, type-checked again for plaintext values, which hold what a plaintext run of the function would hold: an array where the secure run has a tensor, a float where it has an encrypted tensor of one element. (A variable that more than one statement gives a value, in a branch or a loop, holds the type of a reveal instead: an array of floats, which holds a mask of booleans and numbers alike.) It exists when the code is written as [one algorithm for many secure types](../tutorials/one-algorithm-many-types.md). Where it does not, the report says so:

| Reason in the report | What it means |
|---|---|
| `f() has no plaintext version here: ...` | `f` does not compile for plaintext arguments. The compiler's message follows. Typical: a protocol function (`mpc.arithmetic...`), a method that only secure types have (`x.via_mpc(...)`), a `compile_error` in a type-specific branch. |
| `its plaintext version raised ...` | The plaintext version compiled and raised at run time. `PlaintextVersionCommunicates` is raised for it when it uses the network, a barrier (`mpc.comms.sync_parties()`) or a PRG stream it shares with another party: a plaintext computation sends nothing and shares no randomness, and the trusted dealer, which runs no check, would not answer. |
| `it uses h, a value of a type the debugger keeps no plaintext copy of`, `its value is of a type the debugger keeps no plaintext copy of` | `h` is an object with secure fields (a model such as `LinReg`, a dictionary, an `Optional`). The debugger follows secure values, and tuples and lists of them; a statement such as `model.fit(mpc, X, y)` or `model = LinReg(w).fit(...)` is reported as unchecked. A secure value read from such an object (`w = model.w`) enters as an input. Put `@debug` on the functions that work on the tensors. |
| `it changes model.w, which the debugger keeps no plaintext copy of`, `it changes G, a global`, `its secure arguments are not variables of this function` | A call made for what it does to a secure value that no variable of the function stands for: a field of an object (`model.w += g`, `halve(mpc, model)`), a global, or an expression. Nothing is compared; in step mode the variables that share storage with that value are read again from the secure run where they are next used. |
| `it gives a callee the public object s, which the debugger cannot copy ...` | The callee may change `s`, so its plaintext version must get a copy of its own. Arrays, lists, tuples, dictionaries and sets are copied; a class needs a `__deepcopy__` method. |
| `an expression with a loop or a branch inside (a comprehension)` | Write the comprehension as a loop to have its statements checked. |
| `the statements of a loop that runs in parallel are not followed` | The checks reveal one value at a time, in program order: the statements of a `@par` loop are left as they are, and one line stands for the loop. |
| `inside mpc.delayed_truncation() fixed-point values are not at their scale ...` | Inside `mpc.delayed_truncation()` the products of `Sharetensor`s stay at twice their scale, and nothing says which values are products: the statements on `Sharetensor`s are not compared there. The checks go on after the block, once its result is truncated (`x.itrunc(mpc)`, itself reported as having no plaintext version). |
| `its plaintext version has another shape (...): a Ciphertensor that holds a vector ...` | A `Ciphertensor` does not say in its type whether it holds a vector or a matrix, so its plaintext copy is the 1 x n matrix that its reveal gives. A statement that indexes a vector reads that matrix differently and is not compared. An `MPU` keeps its rank. |

An unchecked statement costs nothing but the check: the statements after it are checked from the secure values.

Things to keep in mind:

- **Approximations are differences.** A secure function that approximates (a nonlinear function evaluated by a polynomial, an iterative inverse) differs from its exact plaintext version by the approximation error. If that error is above the tolerance, the statement is reported; raise the tolerance to the error you accept.
- **Shares are compared as the numbers they stand for.** A `Sharetensor` is compared as its fixed-point value, or as a signed integer: a zero is exactly zero and the `-1` of a sign is `-1`; a public tensor (`x.I`) is compared as each party holds it. Code that relies on arithmetic modulo the field or ring size (raw shares, bit decompositions) has no meaningful plaintext version.
- **A plaintext version with another shape.** Where the plaintext version of a statement gives as many values in another shape (a column for a row), the statement is reported and the statements after it are checked from the secure values. Where it gives another *rank* (a sum over all elements in the clear, over the rows on shares), the statements that use the result are reported too: the plaintext copy keeps the plaintext rank.
- **The plaintext version runs too.** It runs at the compute parties, after the statement, and only there: the trusted dealer runs none. A callee that prints, prints twice. It may not use the network, a barrier (`mpc.comms.sync_parties()`) or a PRG stream it shares with another party; where it tries, it is stopped and the statement is reported as unchecked (`PlaintextVersionCommunicates`). Public objects that the statement hands to a callee are copied for the callee's plaintext version, so the callee changes them once.
- **Randomness.** Public draws from the global stream (inside `mpc.randomness.global_stream()`) are the same in the plaintext version: it draws from the global stream what the statement drew, so a random sketch is the same in both. The secure types' `rand` methods (`x.rand("normal", mpc)`) are secret draws: they enter as inputs, also inside a larger statement. A function of your own that draws from a private stream draws other values in its plaintext version, and the statement is reported as a mismatch: draw inside `mpc.randomness.global_stream()`.
- **Callees that change what they are not given.** This is the one way `@debug` can change what a function computes. A callee that changes public state it is not given (a global, an object it reaches some other way) changes it again in its plaintext version, at the compute parties and not at the trusted dealer: the function's own result can change (a step counter counts twice), and the parties can fall out of step (a global that decides which protocol runs next). A callee that changes a secure value it is not given (through a global) changes it where the debugger does not look: the statements that read the value afterwards are compared with a copy that missed the change, and are reported as mismatches. Pass such state as an argument (arguments are copied for the plaintext version), or keep such callees out of `@debug` functions.
- **Values too small for fixed point.** A value below the fixed-point precision (`x * 1e-6`, squared) is zero in the secure run and agrees with its plaintext version within the tolerance. In step mode the statements that use it start from the secure run's zero, so they agree too; drift mode shows the loss where the value is scaled back up. A plaintext function evaluated at the edge of its domain on a revealed value gives `nan`, and the statement is reported: the square root of a zero that the secure run holds as `-1e-10`.
- **Arguments that a call changes.** `y = f(mpc, x)` is checked for `y`. If `f` also changes `x` in place, that change is not compared (in step mode `x` is read again from the secure run where it is next used). Write the call as a statement of its own, `f(mpc, x)`, to have `x` compared.

## Switches

The switches are read from the environment at start, and are fields of `mpc.debugger` afterwards.

| Environment variable | `mpc.debugger` | Default | |
|---|---|---|---|
| `SEQURE_DEBUG` | `set_mode(...)`, `mode` | `step` | `step`, `drift` or `off` (`on`, `yes`, `true` and `1` stand for `step`; `no`, `false` and `0` for `off`). With `off` no check runs and nothing is revealed. |
| `SEQURE_DEBUG_TOLERANCE` | `tolerance` | `2^-(F/2)` (`1.5e-5` at the default `F = 32`) | Tolerance for secret-shared values (`Sharetensor`). |
| `SEQURE_DEBUG_HE_TOLERANCE` | `he_tolerance` | `1e-3` | Tolerance for encrypted values (`Ciphertensor`, `MPP`, `MPA`, `MPU`). |
| `SEQURE_DEBUG_VERBOSE` | `verbose` | off | Print every check. |
| `SEQURE_DEBUG_STRICT` | `strict` | off | Stop the run at the first mismatch, with an `AssertionError`. |

A value agrees when `|secure - plaintext| <= tolerance * (1 + |plaintext|)`. A tolerance is a finite number that is not negative; any other value of the variables stops the run at start. A public number beside a secure value (the `loss` of `return w, loss`) is compared with the larger of the two tolerances; public integers and booleans must be equal.

Every party must run the checks in the same mode, or none: the compute parties reveal the checked values together, and step mode reveals values that drift mode does not. The parties compare the mode at start, with their other settings, and a run where they differ stops there. Change `mpc.debugger` in the program only where every party runs the same code.

A function reads the mode when it is called: turning the checks on or off inside a `@debug` function takes effect at its next call.

The error of strict mode is raised at the compute parties, where the checks run, and not at the trusted dealer. It is meant to end the run; a program that catches it and carries on leaves the dealer out of step.

What the checks found is available to the program:

```python
result = my_function(mpc, x)
assert mpc.debugger.mismatches == 0

for site in mpc.debugger.find("my_function"):      # the statements whose label contains the text
    print(site.label, site.visits, site.ok, site.mismatches, site.unchecked, site.max_error)
    print(site.note)      # its first mismatch
    print(site.reason)    # why it was not checked

mpc.debugger.report()   # the summary, now
mpc.debugger.reset()    # forget the records
```

## Notes

- `@debug` goes with `@sequre` and needs the function to take `mpc` as an argument: the checks reveal through it. Import it from the package (`from sequre import debug`).
- A function called with plaintext arguments only is left as it is.
- A `@debug` function called from a loop that runs in parallel (`@par`) runs without its checks there (the report says so once): the checks reveal one value at a time, in program order.
- `@debug` on a generator (a function that `yields`) is a compile error.
- The statistics (`mpc.stats`) count the function, not its checks.
- The checks cost time: every check is a reveal, and in step mode the plaintext copies are read again from the secure run after a statement that may have changed secure values in place (an update in place, a call that is given a secure value). A list of secure values is read again as a whole.
- Compilation takes a few seconds longer, for the plaintext versions. The checks work in debug and `-release` builds alike; a loop over `enumerate(...)` reports its loop variable, and a list built by concatenating lists of secure values (`xs + [y]`) is checked, in a debug build only.
- A program without a `@debug` function ignores the switches: nothing is added to it.
