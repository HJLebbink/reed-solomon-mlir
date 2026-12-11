# The XOR networks in `nets/`

A coefficient-bit kernel runs a network of XORs and multiplies. [kernels.md](kernels.md) explains
the network. The greedy builder of the generator builds the network of every shape. A shape can also
take the network from a text file in `nets/`. This document explains those files and the search that
writes the files.

## Two kinds of network

A shape has up to two networks, one per kind of XOR that the targets of the shape have:

| Kind    | Holds                     | Targets                                       |
| ------- | ------------------------- | --------------------------------------------- |
| binary  | XORs of two values only   | AVX2, 256-bit GFNI, NEON without SHA3         |
| ternary | also XORs of three values | AVX-512 with and without GFNI, NEON with SHA3 |

The ternary targets do a ternary XOR in one instruction.

## The committed files

The name of a file gives the shape, the beta of the outputs and the kind, for example
`nets/12x4-145-ternary.txt`. `nets/` holds four files:

| File                   | XORs                    | Greedy builder | Kernels that use the file |
| ---------------------- | ----------------------- | -------------- | ------------------------- |
| `12x4-145-ternary.txt` | 39, of which 25 ternary | 63 binary      | AVX-512 GFNI, 12x4        |
| `10x4-130-binary.txt`  | 52 binary               | 54 binary      | 256-bit GFNI, 10x4        |
| `14x2-2-ternary.txt`   | 15, of which 13 ternary | 31 binary      | NEON with SHA3, 14x2      |
| `14x2-2-binary.txt`    | 27 binary               | 31 binary      | NEON without SHA3, 14x2   |

A file stays in `nets/` only when the kernels of the file measured faster:

- The network of `10x4-130-binary.txt` makes the 256-bit GFNI kernel of 10x4 about 5% faster on an
  Intel Core i9-11900K. No dispatch table holds a row for that kernel today.
- The kernels of the two 14x2 files measure up to 7.7% above the greedy kernels at 4096 bytes on the
  Arm Cortex-X925 and Cortex-A725 cores of an NVIDIA GB10.

14x2 with beta 3 on AVX-512 GFNI has no file. The search found a ternary network of 15 XORs, where
the greedy builder writes 28. The kernel from that network was byte for byte the same as the greedy
kernel. LLVM folds the binary XORs of the greedy network into the same ternary XORs. A file would
therefore buy nothing.

## How `lower` uses a file

1. `lower` reads the file.
2. `lower` checks the network against the encode matrix of the shape. The check applies the network
   to all single-bit inputs and to random inputs.
3. `lower` refuses a binary file that holds a ternary XOR.
4. Only after these checks does `lower` write a kernel from the network.

A file that fails a check stops the lowering with an error. `lower` does not fall back to the greedy
builder. A silent fallback would leave unknown which network a kernel came from. The report of
`lower` says `from the committed network` or `from the greedy pass` for each kernel.

## The file format

A file holds these lines, in this order:

1. blank lines and comment lines that start with `#`, anywhere;
2. the shape;
3. the beta of every output;
4. one line per signal.

An example, with an explanation beside each line:

    shape 12x4                  the counts of inputs and outputs of the network
    beta 145 145 145 145        the field element that folds the levels of each output
    g0 = xor in0 in2            a binary or a ternary XOR
    g1 = xor g0 in8 in11
    h0_7 = g1                   the Horner value of output 0 and level 7
    m0_7 = mul h0_7             that value multiplied by the beta of output 0
    h0_6 = xor g3 m0_7          the level below, folded with the multiply
    h3_6 = h0_6                 an output that shares the Horner step of a level
    out0 = h0_0                 the signal of an output of the shape

- An operand is `zero`, or `in<j>` for input register j, or a name that a line above defined.
- A gate is a binary or a ternary XOR.
- A line of one name copies a signal that another line already wrote. Such a line lets one gate or
  one multiply serve two outputs.
- `m<i>_<k>` multiplies the Horner value `h<i>_<k>` by the beta of output i. The constant comes from
  the shape, so a file names no other constant.
- `h<i>_<k>` is the Horner value of output i at level k. The value XORs two parts: the inputs whose
  coefficient in output i holds coordinate bit k, and the multiply of the value one level above.
- `out<i>` names the same signal as `h<i>_0`.
- A file leaves out a gate that no output reaches. The kernel pays for nothing that the kernel does
  not read.

## The search

`xtask search net` looks for a network with fewer gates than the greedy builder makes. The search
writes a network for each kind that a shape needs, or for the kind that `--xor` names. The search
differs from the greedy builder in three ways:

- **One problem for all values.** The greedy builder first builds the 8 sums of each output. Horner's
  rule then combines the 8 sums into the output. The search writes every Horner value of every output
  as one XOR of inputs and multiply results. One gate can then serve values of different levels and
  outputs.
- **Ternary XORs.** A ternary network may hold ternary XORs. The greedy builder adds binary XORs
  only.
- **Many tries.** The search runs a greedy method 200 times. After the first run, the search
  sometimes takes a gate that is not the best, so the runs differ. After each run, the search removes
  1 to 4 gates at random and builds the network again, 24 times. The search keeps the network with
  the fewest gates.

The `--seed` flag fixes every random choice. The same seed therefore writes the same file on every
machine. The search writes a file only when the network costs fewer instructions than the greedy
network. When the file of the shape already exists, the new network must also cost fewer
instructions than the network in that file. `--force` writes the file in every case.

The search saves instructions, not XOR work. A ternary XOR does the work of two binary XORs. Counted
that way, the 39 gates of `12x4-145-ternary.txt` hold 64 binary XORs, and the greedy network of beta
145 holds 63. Each ternary XOR is still one instruction.

## No network is proven minimal

Neither the greedy builder nor the search proves a lower bound:

- An exhaustive search covers every set of rows on 4 inputs: 32767 sets. For 6256 of those sets, the
  greedy builder needs more XORs than the least possible number.
- An example: for the rows bc, abc, bd, abd and acd, the least number is 5:

  ```
  bc = b^c, abc = a^bc, bd = b^d, abd = a^bd, acd = abc^bd
  ```

  The greedy builder uses 7, because the greedy builder never XORs two whole rows.

- The same gap shows at full size. For 12x4 with beta 145, the greedy builder needs 63 binary XORs.
  `xtask search net --xor binary` finds a network of 57.
- The general problem is to find the shortest linear program over GF(2). That problem is NP-hard, so
  no fast tool can promise the fewest XORs for every matrix.

A smaller network is also not always faster code. Register pressure, the order of the instructions
and the folding into ternary XORs decide the time. `xtask bench` and `xtask search` stay the final
judge, not the counts.

## Drawing a network

`xtask graph` draws the network of a shape three times. Each drawing takes away one kind of sharing,
so the saving of each kind shows:

| Sharing level           | Row XORs of 12x4, beta 2 | Whole network, with Horner XORs |
| ----------------------- | ------------------------ | ------------------------------- |
| no sharing              | 148                      | 176                             |
| identical rows once     | 78                       | 101                             |
| Paar's pair elimination | 43                       | 66                              |

At the full level, the command draws the committed network when `nets/` holds a file of the shape.
`--xor` names the kind of that file, ternary by default. `--beta 145` therefore shows the network
with the ternary XORs. The command writes the documents into the current directory unless `--dir`
names another directory. Graphviz renders a drawing:

    cargo xtask graph --dir /tmp/graphs
    dot -Tsvg /tmp/graphs/cbit-12x4-2-full.dot -o cbit-12x4-2-full.svg
