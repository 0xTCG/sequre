# 3. Distributed data with Shechi

Two hospitals each hold records of their own patients. In this tutorial they train one regression model on all the
records, and neither sees the other's rows. The type that makes this possible is Shechi's `MPU`, the *multiparty
union*.

## Data that stays where it is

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

`examples/linear_regression.codon` first makes stand-in data. Every party draws the same random matrix from a
shared stream, as a substitute for real records:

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

The secure model matches the plaintext one (the data is random, so your numbers differ):

```
CP1:    Plaintext coefficients:
│ 0.9165  │ 0.8336  │ 0.8650  │ 0.8678  │ 0.7671  │
CP1:    Secure coefficients:
│ 0.9165  │ 0.8336  │ 0.8650  │ 0.8678  │ 0.7671  │
```

## What Shechi did for you

**At start, the parties made keys together.** Each compute party generated a share of a secret key. From the shares
they derived one public key for encrypting, plus the keys that multiplying and rotating ciphertexts need. Decrypting
takes all compute parties; no single one can. This setup takes about ten seconds on one machine.

**During training, each step ran where it was cheapest.** Take $X^\top X$, the first thing gradient descent needs.
Each hospital multiplies its own rows by themselves, locally. The sum of the two results is $X^\top X$, and Shechi
keeps it as an additive `MPU`: no row left its owner. Other steps run on ciphertexts, and steps that encryption
cannot do, such as comparisons, switch to MPC and back without your asking.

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
