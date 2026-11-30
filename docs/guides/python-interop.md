# Python interop

A Sequre program can call ordinary Python, with any package installed in your Python, through Codon's `@python`
decorator. Use it for the work around the secure computation: reading data, plotting, calling a library that has no
compiled equivalent.

```python
from numpy import array, zeros

from sequre import main
from sequre.types.multiparty_union import MPU


@python
def read_csv(path: str) -> List[List[float]]:
    import csv
    with open(path) as f:
        return [[float(v) for v in row] for row in csv.reader(f)]


@main
def run(mpc):
    rows = array(read_csv(f"data/cp{mpc.pid}.csv")) if mpc.pid else zeros((2, 3))
    X = MPU(mpc, rows, "partition")
    print(f"CP{mpc.pid}:\tcolumn sums: {X.sum(0).reveal(mpc)}")


run()
```

Each compute party reads its own CSV file with Python's `csv` module, and the rows go into an `MPU`. The body of
`read_csv` runs in the Python interpreter; everything else is compiled.

## How it works

- The body of a `@python` function is Python. Import what you need inside it.
- Arguments and return values are converted between the two worlds. Keep the signature to plain types: `int`,
  `float`, `str`, `List`, `Dict`, `Tuple`.
- `from python import module` makes a Python module available in the same way.
- Pass plain data across the boundary, not secure values. Build and reveal secure types on the compiled side.

[Codon's documentation](https://docs.exaloop.io/integrations/python/python-from-codon/) describes the conversions
in full.

## What it needs

The Python shared library (`libpython`) must be found at run time, through the `CODON_PYTHON` environment variable.

- **`sequre run`** sets it for you from the `python3` on your `PATH`.
- **A built binary** runs without the launcher, so set it yourself before starting the binary:

```bash
export CODON_PYTHON=$(python3 -c "import sysconfig, glob; d = sysconfig.get_config_var('LIBDIR'); v = sysconfig.get_config_var('LDVERSION'); print(sorted(glob.glob(f'{d}/libpython{v}.so*') + glob.glob(f'{d}/libpython{v}.dylib'))[0])")
./my_protocol --local
```

Programs that do not use `@python` or `from python import` need none of this.

## If it fails

| Message | Cause | Fix |
|---|---|---|
| `libpython3.x.so: cannot open shared object file`, or `libpython.so: cannot open ...` from a built binary | No Python library was found | Set `CODON_PYTHON` as above |
| `undefined symbol: PyObject_CallOneArg` | The library that was found belongs to an older Python (3.10, for instance) than Codon supports | Set `CODON_PYTHON` to a newer Python's library |

The second case arises with a conda Python: the launcher cannot locate conda's library and falls back to the
system's. The command above finds the right one.
