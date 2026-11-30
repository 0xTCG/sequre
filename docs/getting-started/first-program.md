# Your first program

This page takes you from an empty file to a secure computation running on your machine: an average salary, and a
count of salaries above a threshold, computed without any function seeing a salary.

## Write it

Save this as `first.codon`:

```python title="first.codon"
--8<-- "examples/first_program.codon"
```

## Run it

```bash
sequre first.codon --local --skip-mhe-setup
```

Sequre first compiles the program to native code, which takes well under a minute, and prints its progress. Then the
parties run. Among lines about connections and random seeds, you will see:

```
CP0:    MPC initialized on the ring 2^174
CP0:    average salary: 0.0
CP0:    salaries above 60: 0.0
CP0:    Done
CP1:    MPC initialized on the ring 2^174
CP1:    average salary: 59.1875
CP1:    salaries above 60: 2.0
CP1:    Done
CP2:    MPC initialized on the ring 2^174
CP2:    average salary: 59.1875
CP2:    salaries above 60: 2.0
CP2:    Done
```

## What happened

`--local` started three parties on your machine, and each ran the whole program:

- **CP1 and CP2** are the *compute parties*. They hold the secret shares and print the results.
- **CP0** is the *trusted dealer*. It hands out the random values the protocols need and learns no result, which is
  why it prints `0.0`.

Line by line:

1. **`@main`** marks the entry point. It sets up this party, connects it to the others and passes the `mpc`
   environment to your function. Call the `@main` function exactly once.
2. **`Sharetensor.enc(mpc, [...])`** splits each salary into *additive shares*. CP1 and CP2 each get one share of
   every salary. A share on its own looks like random noise; only the sum of both shares is the salary.
3. **`@sequre`** marks a function that computes on secure values. Inside it, ordinary operators become protocols:
   the sum is added up share by share at each party, and `>` runs a comparison protocol that yields shares of 0 or 1.
4. **`.reveal(mpc)`** combines the shares of a result at the compute parties. It is the only place where a value
   comes out in the clear, so what you reveal is what the parties learn.

`--skip-mhe-setup` skips the generation of encryption keys, which takes about ten seconds. This program uses secret
sharing only, so it does not need them. Programs that use Shechi's types, from
[tutorial 2](../tutorials/one-algorithm-many-types.md) on, run without the flag.

## What was secret here?

Inside the two functions, everything: they worked on shares and saw no salary. But the salaries themselves are
written in the program, where every party can read them. That keeps a first example short; it is not how private
data enters a real run. In [tutorial 4](../tutorials/loading-private-data.md) each party loads data that only it
holds, and in [tutorial 5](../tutorials/running-across-machines.md) the parties run on separate machines.

## Run it faster

By default Sequre compiles in debug mode, which gives full backtraces and slow code. Use `-release` for anything you
time or deploy:

```bash
sequre run -release first.codon --local --skip-mhe-setup
```

[The `sequre` command](sequre-command.md) covers building a binary and the other options.

## Try the bundled examples

The repository has larger examples: neural networks, regression, kinship estimation, nonlinear functions.

```bash
git clone --depth 1 https://github.com/0xTCG/sequre.git && cd sequre
sequre -release examples/linear_regression.codon --local
```

[Examples and applications](../guides/examples.md) lists them all.

## Next

[Core concepts](core-concepts.md) explains the parties, the secure types and who learns what, in ten minutes.
