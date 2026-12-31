# How `xtask lower` turns MLIR into Go and Rust

The Go assembler cannot read LLVM output. `xtask lower` therefore writes the machine code into Go
assembly itself, and into naked functions of the Rust crate. This document lists the sources, the
steps, the checks and the generated files.

## The source files

A kernel is a run of files from `kernels/mlir/`. The first is `common.mlir`, and the last one holds
the function of the kernel.

| Files                                             | Hold                                                                   |
| ------------------------------------------------- | ---------------------------------------------------------------------- |
| `common.mlir`                                     | the pointer type and the address helpers                               |
| `access.mlir`, `masked.mlir`                      | the reads and writes of whole passes, and those of a masked kernel     |
| `gfni.mlir`, `nibble.mlir`                        | the multiply by a coefficient, with GFNI and without                   |
| `lookup.mlir`, `lookup-sve.mlir`                  | the table lookup that `nibble.mlir` calls, on x86 and NEON, and on SVE |
| `body.mlir`                                       | the table kernels                                                      |
| `xor.mlir`                                        | the kernels that XOR a buffer into another one                         |
| `leo-mul.mlir`, `leo-layers.mlir`                 | the loops of a Leopard multiply and of the layers of a transform       |
| `leo-fft*.mlir`, `leo-ifft*.mlir`, `leo-one.mlir` | the butterflies of a transform, and the steps of one and of two layers |
| `leo-unit.mlir`                                   | how a Leopard kernel reads and writes a shard                          |
| `leo-gfni.mlir`, `leo-nibble.mlir`                | the tables of a Leopard constant                                       |
| `leo-gf*.mlir`                                    | the multiply of each field                                             |

The generator writes the body of a coefficient-bit kernel itself, from its network.

**The aliases.** The values of a kernel stand in front of its files as MLIR aliases. The files read
them, and the tool changes no line of a file:

```mlir
!vec = vector<64 x i8>            // the type of one data vector
#pass = 128 : index               // read as: arith.constant #pass
#I = affine_map<() -> (12)>       // read as: affine.for %j = 0 to #I()
#lookup = "llvm.x86.avx2.pshuf.b" // read as: llvm.call_intrinsic #lookup(...)
```

| Alias                                     | Holds                                                               |
| ----------------------------------------- | ------------------------------------------------------------------- |
| `!vec`, `#width`                          | one data vector of the target                                       |
| `!words`, `#affine`                       | the matrix operand and the intrinsic of the affine transform        |
| `!pair`, `!lanes`, `#half`, `#block`      | the two tables of a coefficient, in registers and in memory         |
| `#lookup`                                 | the intrinsic of the table lookup                                   |
| `#pass`, `#U`                             | the bytes and the data vectors per input of one pass                |
| `#I`, `#O`, `#outputs`                    | the shape of a table kernel                                         |
| `#K`, `#held`, `#add`                     | the coefficients read before the block loop, and the `_xor` form    |
| `!coef`, `!coefs`, `!data`, `!acc`        | the coefficients, the inputs and the accumulators of a table kernel |
| `!unit`, `!rows`, `#P`, `#H`, `#halfrows` | the unit of a Leopard shard and its data vectors                    |
| `!pairs`, `#T`, `#words`, `#tablestep`    | the layout of a Leopard constant                                    |
| `!group`, `#G`, `#add`, `#first`          | the buffers and the variant of a Leopard form                       |

## The steps

1. `mlir-opt` lowers the kernel to the LLVM dialect, and `mlir-translate` writes LLVM IR.
2. `opt -O3` and `llc` compile the kernel for the CPU model of its target or of its row. They get only
   the features that the dispatch gate of the target promises.
   `llc` also reports the bytes of stack that the kernel takes.
3. `llvm-mc` assembles the code together with the constants that it reads, so the code reaches them
   without a relocation. `llvm-objdump` lists the instructions.
4. The tool writes the bytes into the Go assembly and into the Rust crate, from the same run.

Some targets give `llc` flags of their own, which keep more values in registers.
`rust/xtask/src/kernels.rs` lists the flags with their reasons. The word `plain` behind a row of
`kernels/rows/` marks a kernel that runs faster without them.

| Target               | CPU model        |
| -------------------- | ---------------- |
| AVX-512 with GFNI    | `sapphirerapids` |
| 256-bit GFNI         | `alderlake`      |
| AVX-512 without GFNI | `skylake-avx512` |
| AVX2                 | `haswell`        |
| 256-bit SVE          | `neoverse-v1`    |
| NEON with SHA3       | `cortex-x925`    |
| NEON without SHA3    | `neoverse-n1`    |

## The checks

`lower` stops with an error when a kernel:

- holds a relocation, or a call or a jump out of its own code;
- puts an SVE register on the stack;
- names a register that the generator reserves on arm64: x18, x26, x27 or x28, which holds the Go goroutine pointer;
- reaches more than 4096 bytes of stack on x86-64.

`lower --check` compares the text of every generated file with the file in the repository and writes
nothing. It fails with the name of every file that differs or is missing.

## The generated files

| Files in `go/`                                      | Hold                                         |
| --------------------------------------------------- | -------------------------------------------- |
| `galois_gf256_amd64`, `_arm64`                      | the table kernels                            |
| `galois_gf256cbit_amd64`, `_arm64`                  | the coefficient-bit kernels                  |
| `galois_leo_amd64`, `_arm64`                        | the Leopard kernels                          |
| `galois_xor_amd64`, `_arm64`                        | the XOR kernels                              |
| `galois_gf256_dispatch_rows_amd64.go`, `_arm64.go`  | the rows and the list of the dispatch tables |
| `galois_gf256_dispatch_small_amd64.go`, `_arm64.go` | the kernel pairs of the grid                 |

The names of the first four rows stand for a file `.s` with the assembly and a file `.go` with the
declarations.

| Files in `rust/reedsolomon/src/`                                     | Hold                                          |
| -------------------------------------------------------------------- | --------------------------------------------- |
| `neon_sha3.rs`, `neon_nosha3.rs`, `neon_sve256.rs`                   | the kernels, rows and pairs of an arm64 table |
| `x86_gfni512.rs`, `x86_gfni256.rs`, `x86_avx512bw.rs`, `x86_avx2.rs` | the same of an x86 table                      |
| `neon_leo.rs`, `x86_leo.rs`                                          | the Leopard kernels                           |
| `neon_xor.rs`, `x86_xor.rs`                                          | the XOR kernels                               |

The coefficient-bit rows of the `sve256` table name kernels of the `neon` table, so `neon_sve256.rs`
imports them from `neon_sha3.rs`.

## The Go function of a kernel

A kernel becomes two assembly functions. The first holds the machine code as data, one line for
each instruction with its text as a comment. It starts on a cache line, so the speed of its loops does not depend on the
kernels before it.

The second is the glue. It loads the Go arguments into the registers of the C calling convention and
calls the first. A kernel never checks the stack bound, so the glue makes its stack safe:

1. Go checks that the goroutine stack holds the frame of the glue.
2. The glue moves the stack pointer up into that frame, by the bytes that the call and the kernel use.
3. The glue calls the kernel and moves the pointer back.

The frame holds that move and at least 128 bytes more. `frame_plan` in `rust/xtask/src/goasm.rs`
computes both numbers.

A table kernel of the shape 1x1 also has a slice entry, which takes its two shards as plain slices. The
entry jumps to the kernel and has no frame, so such a kernel may use no stack.

## The Rust function of a kernel

Each kernel is one naked function, whose body is the machine code. The compiler gives every version of
the crate symbols of its own, so one program can hold several versions. The compiler aligns a function
to 16 bytes only. The body therefore starts with a jump to the next cache line, where the bytes stand.

A call of the function is an ordinary call. The kernel makes its own frame, calls nothing, and keeps
the registers that the convention asks it to keep.

| Architecture | Registers              | Convention                  | Rust declaration  |
| ------------ | ---------------------- | --------------------------- | ----------------- |
| arm64        | X0 to X4               | Arm procedure call standard | `extern "C"`      |
| x86-64       | RDI, RSI, RDX, RCX, R8 | System V                    | `extern "sysv64"` |

The arguments stand in the registers in this order:

| Kernel                     | Arguments                                                                                                 |
| -------------------------- | --------------------------------------------------------------------------------------------------------- |
| of a dispatch table        | the coefficients, the headers of the inputs, the headers of the outputs, the start offset, the byte count |
| XOR                        | the buffers, the byte count                                                                               |
| Leopard, multiply          | the constant, the buffers to read and to write, the byte count                                            |
| Leopard, one or two layers | the lists of the buffers to write and to read, the stride, the byte count, the constants                  |

On Windows, `extern "C"` passes arguments in other registers. The x86-64 kernels are declared
`extern "sysv64"`, so a Windows build calls them correctly too.

Windows commits the stack of a thread one page at a time, when code touches the guard page below the
committed part. The kernels do not probe the stack, which is why `lower` limits an x86-64 kernel to
4096 bytes. The deepest one reaches 4088 bytes.
