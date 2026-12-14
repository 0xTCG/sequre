# Decorators

_Defined in `stdlib/sequre/attributes.codon`, `stdlib/sequre/runtime.codon` and `stdlib/sequre/decorators.codon`_

Four decorators shape a Sequre program: `@main` starts it, `@sequre` marks its secure functions, `@debug` checks
them, and `@flatten` helps write functions on vectors.

```python
from sequre import main, sequre, debug
```

## `@main`

Marks the entry point of a program. It creates the party's [`mpc` environment](mpc/index.md), connects the party to
the others, runs the key setup, calls your function with `mpc` as its first argument, and closes the run.

```python
from sequre import main, sequre, Sharetensor

@main
def run(mpc, a, b):
    x, y = Sharetensor.enc(mpc, a), Sharetensor.enc(mpc, b)
    print(f"CP{mpc.pid}:\t{(x + y).reveal(mpc)}")

run(7, 13)      # mpc is passed for you
```

- **Local or distributed** is decided on the command line. With `--local`, or without a party ID, the decorator
  starts every party on this machine. With a party ID, it runs as that party of a distributed run. See
  [Program arguments](../getting-started/sequre-command.md#program-arguments).
- **Call the decorated function exactly once.** A second call raises an error.
- **Every party runs the function.** In a local run that means once per party, each in a process of its own.

## `@sequre`

Marks a function that computes on secure values. The compiler rewrites operators inside it whose result is a `Sharetensor` or a `Ciphertensor` (`+`, `-`, `*`, `@`, `/`, `**`, `>`, `<`, `==`, `!=`, and `Ciphertensor` indexing) into protocol calls matching the operands.

```python
@sequre
def weighted(mpc, x, y):
    return x @ y + x * y
```

- The function takes `mpc` as its first argument.
- It runs unchanged on plaintext arrays, `Sharetensor`s and Shechi's types.
- Use it on every function that applies operators to secure values. Outside a `@sequre` function most operators of
  a `Sharetensor` (`*` by a share or a float, `@`, `/`, the comparisons) and all of a `Ciphertensor` raise
  `NotImplementedError`. `MPU`, `MPP` and `MPA` implement their operators themselves.

Import it from the package (`from sequre import sequre`). Programs that use `MPU`, `MPP` or `MPA` must import from
the package in any case: their operations need the conversions it brings in.

## `@debug`

Checks a `@sequre` function against its plaintext self, statement by statement. For every statement that computes a
secure value, the compiler adds the same statement on plaintext copies, and a check that reveals the secure result
and compares the two.

```python
@debug
@sequre
def my_secure_function(mpc, x, y):
    a = x * y        # compared with x_plain * y_plain
    b = a @ a.T
    b[0] += y[0]     # updates in place and returned expressions are checked too
    return b + 1.5
```

!!! danger
    The checks reveal the function's secure values to all compute parties. Use `@debug` on test data only;
    `SEQURE_DEBUG=off` turns the checks off without recompiling.

See the [Debugging](../guides/debugging.md) guide and the [debugger reference](debugger.md).

## `@flatten(idx)`

_Defined in `stdlib/sequre/decorators.codon`_

Flattens the tensor arguments up to position `idx` (counted from 0, after `mpc`) before it calls the function, and
reshapes the result to the shape of the argument at `idx`. It lets a function written for vectors accept matrices.

```python
from sequre.decorators import flatten

@flatten(1)
def my_function(mpc, a, b):
    ...     # a and b arrive as vectors; the result is reshaped to b's original shape
```
