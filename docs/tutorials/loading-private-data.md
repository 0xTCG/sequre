# 4. Loading each party's data

So far the "private" data came from a random generator that all parties shared. In a real computation each party
has a file that only it can read. This tutorial loads such files into secure types with `collective_load`.

## One file per party

Each compute party keeps its rows in a file of its own. All files have the same number of columns; the row counts
may differ. The trusted dealer has no file.

A file holds a matrix in one of two formats:

- **`binary=True`**: the raw 64-bit values, row after row, with no header and no separators.
- **`binary=False`**: text, with the values separated by whitespace.

NumPy writes the binary format directly:

```python
import numpy as np
np.asarray(my_rows, dtype=np.float64).tofile("patients_X.bin")
```

So does Sequre itself, with `write_ndarray` from `sequre.utils.io`. The example program uses it to create stand-in
files, one per compute party:

```python
--8<-- "examples/collective_load.codon:write"
```

!!! tip "File paths"
    In a distributed run each party has its own file system, so every party can use the same path, such as
    `/data/patients_X.bin`. In a local run all parties share one file system: put the party ID in the path, as the
    example does with `cp{mpc.pid}`.

## Load into an `MPU`

Every party makes the same call. Each compute party reads its own file, and the result is one `MPU` over all rows:

```python
--8<-- "examples/collective_load.codon:load-mpu"
```

- **`rows`** is the number of rows *this* party contributes.
- **`cols`** must be the same at every party.
- **`collective_type`** is `"partition"` when each party brings its own records, or `"additive"` when each file holds
  one share of a matrix and the value is the sum of the files.

The parties tell one another only their row and column counts and whether their file loaded, so that all know the
layout of the whole matrix. The rows themselves stay with their owner. The dealer makes the call too, reads nothing,
and holds zeros.

## Load into shares

`Sharetensor.collective_load` takes the same arguments without the mode. Each compute party reads its file and
secret-shares its rows with the others. The result is a `Sharetensor` of all rows, stacked in party order:

```python
--8<-- "examples/collective_load.codon:load-shares"
```

## Run it

The example loads both ways and trains a model on each: a small neural network on the `MPU`, a linear regression on
the shares.

```bash
sequre -release examples/collective_load.codon --local
```

Each compute party prints the network's loss and predictions, then the regression's coefficients and predictions.

## Which loader?

| Call | Result | Use it when |
|---|---|---|
| `MPU.collective_load(..., collective_type="partition")` | `MPU` over each party's own rows | Each party owns distinct records. The usual case |
| `MPU.collective_load(..., collective_type="additive")` | `MPU` whose value is the sum of the files | The data was split into shares beforehand |
| `Sharetensor.collective_load(...)` | `Sharetensor` of all rows | The computation is on shares throughout |
| `MPP.collective_load(...)`, `MPA.collective_load(...)` | The form inside an `MPU`, directly | You need that type's own methods |

[Data in and out](../deployment/data.md) covers the other ways a value becomes secret, and what each reveal
discloses.

## Next

Everything so far ran on one machine. [Tutorial 5](running-across-machines.md) runs this same program with each
party on its own.
