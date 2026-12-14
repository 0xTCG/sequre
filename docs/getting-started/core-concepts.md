# Core concepts

Five ideas explain how every Sequre program behaves: who the parties are, that all of them run the same program,
which secure types hold the data, how values get in and out, and the two ways to run.

## Parties

A Sequre computation has at least three parties.

```mermaid
flowchart LR
    CP0["CP0<br/>trusted dealer"]
    CP1["CP1<br/>compute party, hub"]
    CP2["CP2<br/>compute party"]
    CP0 --- CP1
    CP0 --- CP2
    CP1 --- CP2
```

- **Compute parties** (CP1, CP2, ...) hold the data, as secret shares or ciphertexts, and do the computing. There are
  at least two.
- The **trusted dealer** (CP0) holds no data. It hands the compute parties the random values that make secure
  multiplication, comparison and truncation fast, and it learns no result.
- CP1 is also the **hub**: where a protocol needs one party to add up everyone's contributions, CP1 does it.

Three parties is the default. For more compute parties, set `SEQURE_CP_COUNT` in a local run; in a distributed run
the list of addresses sets the count. See [Network and ports](../deployment/network.md).

The dealer is trusted not to team up with a compute party. The [security model](../security/security-model.md)
states exactly what is assumed and what each party can learn.

## One program, run by every party

Every party runs the same program from top to bottom. `mpc.pid` identifies the current party: `0` for the dealer, `1` and up for the compute parties. The protocols stay synchronized because all parties execute the same operations in the same order: when one sends, another is waiting to receive.

Two rules follow:

- **Every party makes every call on secure values, CP0 included.** Use `mpc.pid` to choose a party's own *data*,
  never to skip an operation.
- **CP0 computes on placeholders.** It passes zeros of the right shape where the others pass data, and it gets
  zeros back from a reveal.

This excerpt from `examples/one_algorithm_many_types.codon` shows both rules. Each compute party takes its own rows,
the dealer takes zeros, and all of them build the tensor and call the function:

```python
--8<-- "examples/one_algorithm_many_types.codon:mpu"
```

## Secure types

A secure type holds data that no single party can read. There are two families.

```mermaid
flowchart TD
    S["Sharetensor<br/>additive secret shares"]
    U["MPU<br/>tensor distributed over the parties"]
    P["MPP<br/>each party holds its own rows"]
    A["MPA<br/>each party holds an additive share"]
    C["Ciphertensor<br/>CKKS ciphertexts at one party"]
    U --> P
    U --> A
    P --> C
    A --> C
```

| Type | What it holds | How it computes | Best used when |
|---|---|---|---|
| `Sharetensor` | Additive shares of a tensor, one share per compute party | MPC protocols among the parties | Data is small or medium, exact fixed-point precision is needed, or logic is comparison-heavy |
| `MPU` | A tensor distributed over the parties, either as owned rows (*partition*) or as shares (*additive*) | Shechi: HE locally where possible, MPC where required, chosen automatically | Each party holds its own records, or linear algebra is large |
| `MPP`, `MPA` | The two underlying forms inside an `MPU` | Same as `MPU` | You need a method exposed only on the underlying type |
| `Ciphertensor` | CKKS ciphertexts held by one party | Homomorphic encryption | You need direct control over encodings and levels |

All of them take `+`, `-`, `*`, `@`, `.T` and indexing, so a function written with these runs on any of them, and
on plaintext arrays too. Comparisons are the exception: a `Sharetensor` compares with anything, an `MPU` with a
public number, and a `Ciphertensor` not at all. [Tutorial 2](../tutorials/one-algorithm-many-types.md) shows one
function on three types, and [Secure types](../guides/secure-types.md) goes deeper.

## Values in, results out

**In.** A value becomes secure when the parties share or encrypt it:

| Call | Whose data becomes secret |
|---|---|
| `Sharetensor.enc(mpc, value)` | The dealer's copy of `value`. Good for constants and test data |
| `Sharetensor.enc(mpc, value, pid, mpc.default_mpc_modulus)` | Party `pid`'s `value`; the other parties' arguments only give the shape |
| `MPU(mpc, my_rows, "partition")` | Every compute party's own rows |
| `MPU.collective_load(...)`, `Sharetensor.collective_load(...)` | A file at every compute party |

**Out.** Nothing leaves a secure type until you reveal it:

| Call | Who learns what |
|---|---|
| `x.reveal(mpc)` on a `Sharetensor` | Every compute party learns the value |
| `x.reveal(mpc)` on an `MPU` | Every compute party learns the whole tensor |
| `x.reveal_local()` on an `MPU` | Each compute party learns its own rows, or its own share. A tensor that exists only as an encrypted sum has no shares: every compute party then learns the whole value |

CP0 learns none of these. Reveal the final result, not the intermediate values: every reveal is a disclosure the
parties must have agreed to. The [security model](../security/security-model.md#what-each-reveal-discloses) has the
full table.

## Local and distributed runs

The same program runs two ways, and nothing in it changes between them:

- **Local run** (`--local`): all parties start on one machine and talk over UNIX sockets. Use it to develop and test.
- **Distributed run** (a party ID instead of `--local`): each party is a process on its own machine, and every pair
  of parties talks over mutual TLS. Use it for real data.

[The `sequre` command](sequre-command.md) has the syntax, and
[tutorial 5](../tutorials/running-across-machines.md) walks through a distributed run.

## Numbers

- **Shares are fixed point.** A `Sharetensor` of real numbers stores them with 32 fractional bits by default, so
  values are exact to about nine decimal places and must stay below $2^{31}$ in magnitude. Integers are exact.
- **Ciphertexts are approximate.** Shechi encrypts with CKKS, which computes on real numbers with a small error.
  Results that went through encryption are typically off by about $10^{-5}$.
- **Ring or field.** Shares live in the ring $\mathbb{Z}_{2^k}$ by default. `--use-field` selects a prime field
  instead; every party must make the same choice.

[Parameters and guarantees](../security/parameters.md) gives the exact sizes and error bounds.

## Coming from Python

A Sequre program is a [Codon](https://docs.exaloop.io/language/overview/) program: Python syntax, compiled ahead of
time with static types. Most Python you write works as it is. Three differences matter in practice:

- **Types are fixed at compile time.** A variable keeps one type for its whole life.
- **`+` and `* n` on lists work element by element** in a Sequre program: `[1, 2] + [3, 4]` is `[4, 6]`, not a
  concatenation. Build lists with comprehensions, or use arrays.
- **You cannot branch on a secret.** See [Conditionals without `if`](../guides/conditionals.md).

## Next

- [The `sequre` command](sequre-command.md): running, building and the program flags.
- [Tutorial 1](../tutorials/secure-functions.md): secure functions on shares.
