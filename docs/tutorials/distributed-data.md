# 3. Distributed data with Shechi

Two hospitals each hold records of their own patients. In this tutorial they train one regression model on all the
records, and neither sees the other's rows. The type that makes this possible is Shechi's `MPU`, the *multiparty
union*.

## Partitioned data locality

A `Sharetensor` cuts every value into shares, and all computing happens on shares. An `MPU` starts from where the
data already is: each compute party keeps its own rows.

```
Global matrix X, 8 rows
  CP1 holds rows 0-3
  CP2 holds rows 4-7
  CP0 holds a placeholder of zeros
```

A party computes on its own rows directly. Rows are encrypted only when a step needs another party's data, and then
under a key that no single party holds.

## Build the tensors

`examples/linear_regression.codon` first generates synthetic data. Every party draws the same random matrix from a shared stream to simulate local records:

```python
--8<-- "examples/linear_regression.codon:synthetic"
```

Then each compute party takes its own slice, the dealer takes zeros, and every party wraps what it has:

```python
--8<-- "examples/linear_regression.codon:partition"
```

Two modes appear here:

- **`"partition"`**: each compute party owns a block of rows. The whole matrix is the blocks stacked.
- **`"additive"`**: each compute party holds a share, and the value is the sum of the shares. The initial weights
  are ones at CP1 and zeros elsewhere, so their sum is ones.

## Train

The model is the same `LinReg` class on both sides. Only the tensors differ:

```python
--8<-- "examples/linear_regression.codon:train"
```

Run it, again without `--skip-mhe-setup`, because an `MPU` needs the encryption keys:

```bash
sequre -release examples/linear_regression.codon --local
```

The secure model matches the plaintext model (data is random, so your numbers will differ):

```
CP1:    Plaintext coefficients:
│ 0.9165  │ 0.8336  │ 0.8650  │ 0.8678  │ 0.7671  │
CP1:    Secure coefficients:
│ 0.9165  │ 0.8336  │ 0.8650  │ 0.8678  │ 0.7671  │
```

## What Shechi did for you

**At startup, the compute parties generated collective keys.** Each compute party generated a share of a secret key, and together they derived a shared public key for encryption plus evaluation keys for multiplication and rotation. Decryption requires all compute parties; no single party can decrypt alone. Key setup takes roughly ten seconds on one machine.

**During training, each step ran in the cheapest domain.** For example, when computing $X^\top X$ in gradient descent, each hospital multiplies its own local rows directly. The sum of those two local products is $X^\top X$, stored as an additive `MPU` without either party's rows leaving its machine. Cross-party steps run on ciphertexts, and operations that CKKS cannot evaluate directly (such as comparisons) switch to MPC and back automatically.

**At the end, `reveal` decrypted the coefficients** with every compute party's help.

## Shares or Shechi?

| | `Sharetensor` | `MPU` |
|---|---|---|
| Where the data is | Cut into shares across the parties | At its owner; encrypted when needed |
| Setup | None | Key generation, once per run |
| Arithmetic | Fixed point, exact to about $10^{-10}$ | Approximate, to about $10^{-5}$ |
| Cost grows with | Rounds of communication | Local computation on ciphertexts |
| Best for | Small and medium data, comparisons, divisions | Records spread across parties, large linear algebra |

You can use both in one program, and move a value from one to the other.
[Secure types](../guides/secure-types.md) has the details.

## Next

The rows in this example came from a random generator. [Tutorial 4](loading-private-data.md) loads each party's real
file instead.
