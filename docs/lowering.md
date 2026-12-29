# How `xtask lower` turns MLIR into Go assembly

The Go assembler cannot read LLVM output. `xtask lower` therefore writes the machine code into Go
assembly itself. This document lists the sources, the steps, the CPU model of each target, and the
checks that stop a bad kernel.

## The source files

The kernels come from the files of `mlir/`:

| File                | Holds                                                               |
| ------------------- | ------------------------------------------------------------------- |
| `body.mlir`         | the loop that every shape and target of the GF(2^8) families shares |
| `common.mlir`       | address helpers that the loop and the targets use                   |
| `gfni512.mlir`      | the loads, stores and multiplies of the AVX-512 GFNI target         |
| `gfni256.mlir`      | the loads, stores and multiplies of the 256-bit GFNI target         |
| `avx512bw.mlir`     | the loads, stores and multiplies of the AVX-512 target with no GFNI |
| `avx2.mlir`         | the loads, stores and multiplies of the AVX2 target                 |
| `neon.mlir`         | the loads, stores and multiplies of the NEON target                 |
| `sve256.mlir`       | the loads, stores and multiplies of the 256-bit SVE target          |
| `xor-body.mlir`     | the loop of the kernels that XOR one buffer into another            |
| `leo-body.mlir`     | the loop of the Leopard kernels                                     |
| `leo-shard.mlir`    | the shard reads and writes that every Leopard target shares         |
| `leo-gfni.mlir`     | the Leopard hooks of the two GFNI targets                           |
| `leo-avx2.mlir`     | the Leopard hooks of the AVX2 target                                |
| `leo-neon.mlir`     | the Leopard hooks of the two NEON targets                           |
| `leo-gfni16.mlir`   | the multiply of a GF(2^16) element on GFNI                          |
| `leo-gfni8.mlir`    | the multiply of a GF(2^8) element on GFNI                           |
| `leo-nibble16.mlir` | the multiply of a GF(2^16) element on AVX2 and NEON                 |
| `leo-nibble8.mlir`  | the multiply of a GF(2^8) element on AVX2 and NEON                  |

## The steps

1. **MLIR to LLVM.** `mlir-opt` lowers the kernel to the LLVM dialect of MLIR. `mlir-translate`
   turns the result into LLVM IR.
2. **LLVM IR to machine code.** `opt -O3` and `llc` compile the kernel for the CPU model of the
   target. `xtask lower` also tells `llc` which feature flags the target may use. A kernel then
   cannot reach an instruction that the dispatch gate of the kernel does not promise.

   Some targets give `llc` flags of their own, which keep more values in vector registers. The
   NEON targets and the SVE target schedule instructions top-down before register allocation. The SVE
   target also tells `opt` and `llc` that an SVE register holds 256 bits. The AVX2 and 256-bit
   GFNI targets turn off the machine combiner, a pass that regroups chains of XOR operations. Each
   of those two targets lists the kernels that run faster with the pass, and `llc` lowers those
   kernels without the flag. The lists are in `rust/xtask/src/kernels.rs`.

3. **Assembly.** `llvm-mc` assembles the code and the constant pool together. The code
   then reaches the pool without a relocation. `llvm-objdump` reads the bytes back out.
4. **Go assembly.** `xtask lower` writes the bytes as `QUAD`, `LONG`, `WORD` and `BYTE` lines in a
   `NOSPLIT|NOFRAME` function. The first line of each instruction carries the instruction as a
   comment. The function starts with `PCALIGN $64`. Go places amd64 functions at 32-byte
   boundaries and arm64 functions at 16-byte boundaries only, so the speed of a kernel would depend
   on the kernels before it. With the 64-byte start, each kernel loop falls on the same cache lines
   in every build, as in the Rust crate.
5. **Glue.** A glue function with the Go signature loads the Go arguments into the registers of the
   C calling convention and calls the bytes. The Go file beside the assembly file declares the glue
   function.

Two runs of `lower` write the same bytes. Each kernel lowers on a worker thread into a buffer of
the kernel. The tool appends the buffers in the order of the generator tables.

## The stack frame of the glue

A kernel may use stack space below the stack pointer that the kernel gets. The kernel never checks
the stack bound. The glue function makes that safe:

1. When the glue function starts, Go checks that the goroutine stack can hold the frame of the glue
   function. Go grows the stack when the frame does not fit.
2. Before the call, the glue function moves the stack pointer up into the frame, by the bytes that
   the call and the kernel use.
3. After the call, the glue function moves the stack pointer back.

The frame holds that move plus 128 bytes. Every byte that the kernel writes then lies inside the
frame that Go checked. `frame_plan` in `rust/xtask/src/kernels.rs` computes both numbers.

On amd64 the glue keeps the pointer of the call in BX. The C calling convention makes BX a register
that the callee keeps, so the kernel hands BX back before it returns. The glue never writes BP. Go
keeps BP as the frame pointer that the runtime, the profilers and the debuggers unwind with. The Go
assembler saves and restores BP on its own around a function with a frame.
On arm64 the glue moves the pointer back down with an instruction of its own, so the arm64 glue
needs no register for the pointer.

## The CPU model of each target

| Target               | CPU model        |
| -------------------- | ---------------- |
| AVX-512 with GFNI    | `sapphirerapids` |
| 256-bit GFNI         | `alderlake`      |
| AVX-512 without GFNI | `skylake-avx512` |
| AVX2                 | `haswell`        |
| 256-bit SVE          | `neoverse-v1`    |
| NEON with SHA3       | `cortex-x925`    |
| NEON without SHA3    | `neoverse-n1`    |

LLVM picks the order of the instructions for the CPU model.

## The checks

The tool stops with an error when a kernel:

- holds a relocation or a branch out of the code of the kernel;
- puts an SVE register on the stack;
- writes x28 on arm64, which holds the Go goroutine pointer;
- changes a register x18 to x30 on arm64 without restoring the register.

`lower --check` lowers the kernels of the run into a directory of its own inside the work directory,
with one file per kernel step, named after the kernel. The flag
`--work` names that directory, which is `target/xtask` under `rust/` when the flag names none. The
check then compares every generated file of the run with the file of the same name in the package
that `--out` names. The check writes nothing into that package. The carriage returns of both
texts go away before the comparison, because a Windows checkout can hold CRLF where the tool wrote
LF. The check fails and names every file that differs, together with every generated file the
package is missing. The directory of the run goes away when the run ends, whether the check passed
or failed.

## The generated files

| File                                               | Holds                                                      |
| -------------------------------------------------- | ---------------------------------------------------------- |
| `galois_gf256_amd64.s`, `galois_gf256_amd64.go`    | the table kernels of the x86 targets                       |
| `galois_gf256_arm64.s`, `galois_gf256_arm64.go`    | the table kernels of the NEON and SVE targets              |
| `galois_gf256cbit_amd64.s`, `.go`                  | the coefficient-bit kernels of x86                         |
| `galois_gf256cbit_arm64.s`, `.go`                  | the coefficient-bit kernels of NEON                        |
| `galois_leo_amd64.s`, `galois_leo_amd64.go`        | the Leopard kernels of the x86 targets                     |
| `galois_leo_arm64.s`, `galois_leo_arm64.go`        | the Leopard kernels of the NEON targets                    |
| `galois_xor_amd64.s`, `galois_xor_amd64.go`        | the XOR kernels of the x86 targets                         |
| `galois_xor_arm64.s`, `galois_xor_arm64.go`        | the XOR kernels of the NEON targets                        |
| `galois_gf256_dispatch_rows_amd64.go`, `_arm64.go` | the rows of the dispatch tables, from the files of `rows/` |
| `galois_gf256_dispatch_small_amd64.go`             | the kernel pairs of the grid of x86                        |
| `galois_gf256_dispatch_small_arm64.go`             | the kernel pairs of the grid of NEON                       |
| `rust/reedsolomon/src/neon_sha3.rs`                | the kernels of the NEON table of a core with SHA3          |
| `rust/reedsolomon/src/neon_nosha3.rs`              | the kernels of the NEON table of any core                  |
| `rust/reedsolomon/src/neon_sve256.rs`              | the kernels of the table of 256-bit SVE registers          |
| `rust/reedsolomon/src/x86_gfni512.rs`              | the kernels of the GFNI table of 512-bit vectors           |
| `rust/reedsolomon/src/x86_gfni256.rs`              | the kernels of the GFNI table of 256-bit vectors           |
| `rust/reedsolomon/src/x86_avx512bw.rs`             | the kernels of the AVX-512BW table                         |
| `rust/reedsolomon/src/x86_avx2.rs`                 | the kernels of the AVX2 table                              |
| `rust/reedsolomon/src/x86_leo.rs`, `neon_leo.rs`   | the Leopard kernels of x86 and of NEON                     |
| `rust/reedsolomon/src/x86_xor.rs`, `neon_xor.rs`   | the XOR kernels of x86 and of NEON                         |

The first line of each file names this repository as the generator.

The seven table files of the Rust crate hold the machine code of every kernel that a row, a kernel pair
or a masked tail of the dispatch tables names. The coefficient-bit rows of the `sve256` table name
kernels of the `neon` table. `neon_sha3.rs` holds the machine code of those kernels, because the crate
can define a symbol only once. A pair of the AVX2 table whose setting covers more than one piece of the
work of upstream names four kernels. The pair names the two builds of the narrow pass and the two builds
of the wide pass.

Each kernel is one operand of a `core::arch::global_asm!` call. The bytes come from the same run that
writes the Go files, so both languages always run the same build of a kernel.

The label of a kernel is its entry, and the first instruction of the kernel follows it directly. LLVM
placed the loops of a kernel for an entry aligned to 64 bytes, so the label is aligned to 64 bytes. A
call of the label is an ordinary call under the calling convention the bytes were compiled for:

- the kernel moves the stack pointer before it stores anything, so the caller needs no frame of its own
  for the call;
- it calls nothing;
- it keeps every register the convention asks it to keep.

A kernel of a dispatch table reads five arguments: the coefficient argument, the list of the input shard headers, the list
of the output shard headers, the start offset and the byte count.

| Architecture | Registers              | Convention                  | Rust declaration  |
| ------------ | ---------------------- | --------------------------- | ----------------- |
| arm64        | X0 to X4               | Arm procedure call standard | `extern "C"`      |
| x86-64       | RDI, RSI, RDX, RCX, R8 | System V                    | `extern "sysv64"` |

The other kernels take their arguments in the first of these registers, in this order:

- An XOR kernel takes its buffers and then the byte count.
- A Leopard kernel of two buffers takes the buffers, the block of the constant and the byte count.
- A Leopard kernel of four buffers takes the list of the buffers, the block of the three constants and the
  byte count.

On Windows, `extern "C"` means the Windows convention, which passes arguments in other registers. The
x86-64 kernels are declared `extern "sysv64"`, so the Windows build calls them correctly too.

Windows commits the stack of a thread one page at a time, when code touches the guard page below the
committed part. The kernels do not probe the stack. `lower` therefore fails for an x86-64 kernel that
reaches more than 4096 bytes below its entry. The deepest x86-64 kernel reaches 4088 bytes.

Each table file also holds the rows and the pairs of its table. They come from the files of `rows/`, as
those of the Go package do, so the crate and the package run the same dispatch. `lower --check` compares
the files of the crate the way it compares the Go files.
