# reed-solomon-mlir

A Reed-Solomon erasure codec for Go and for Rust, whose inner loops are written in MLIR and compiled to
machine code for x86-64 and arm64.

- `go/` is a Go package with the API of
  [`github.com/klauspost/reedsolomon`](https://github.com/klauspost/reedsolomon), called upstream
  below. A program switches to it with one line in its `go.mod`.
- `rust/reedsolomon/` is a Rust crate with the same functions. It writes the same bytes as the Go
  package.
- `kernels/` holds what the kernels are made of. The tool in `rust/xtask/` turns that into the machine code of
  both libraries.

## Speed

The package is tuned for the way MinIO stores an object: one block of 1 MiB at a time, cut into
data shards and parity shards. [docs/workload.md](docs/workload.md) describes that path.

On one core of an Intel Core i9-11900K, with one goroutine, against upstream v1.15.0:

| Call on one 1 MiB block             | Upstream MB/s | `go/` MB/s | Ratio |
| ----------------------------------- | ------------: | ---------: | ----: |
| Encode, 8 data and 4 parity shards  |        53,614 |     54,565 |  1.02 |
| Encode, 12 data and 4 parity shards |        51,860 |     66,035 |  1.27 |
| Rebuild one lost data shard, 12+4   |       105,219 |    114,540 |  1.09 |
| Rebuild four lost data shards, 12+4 |        61,896 |     79,827 |  1.29 |

A MinIO erasure set can have 64 shapes. Over all of them, the encode is 16% faster on average and a
rebuild 8% faster. Of the 290 rows, five are more than 2% slower. The slowest is a rebuild of 9 data
and 7 parity shards, at 0.92 of the speed of upstream.

[COMPARISON.md](COMPARISON.md) holds every measured row and the commands that measure them.

## Use the Go package

Add a `replace` directive to the `go.mod` of your program:

    replace github.com/klauspost/reedsolomon => github.com/HJLebbink/reed-solomon-mlir/go v1.0.0

A path to a checkout of this repository, as `../reed-solomon-mlir/go`, takes the place of the module and
the version too.

The module keeps the upstream path, so no import changes. The generated kernels are committed in
`go/`, so a build needs Go 1.25 or later and nothing else.

The package offers the API of upstream v1.14.2:

- the `Encoder` and `Extensions` interfaces, and the options of `New`;
- the stream encoder;
- the Leopard codecs of GF(2^8) and GF(2^16), which code with a fast Fourier transform;
- the low level calls, such as `GalMulSlice`.

Upstream v1.15.0 added the Cheetah codec (`WithCheetah`), which this package does not have. Every other
exported name of v1.15.0 is here. The package writes the same bytes as v1.15.0.

`New` picks the fastest kernel for the CPU and the shape once. The instruction set options of
upstream, such as `WithAVX2(false)`, take kernels away as upstream does.
[docs/dispatch.md](docs/dispatch.md) lists which shapes have a kernel on which CPU.

## Use the Rust crate

Add the crate to the `Cargo.toml` of your program:

    reedsolomon = { git = "https://github.com/HJLebbink/reed-solomon-mlir", tag = "go/v1.0.0" }

The crate offers the functions of the Go package in the form that Rust programs use:

| Go                                                  | Rust                                                                      |
| --------------------------------------------------- | ------------------------------------------------------------------------- |
| `New(12, 4)`                                        | `ReedSolomon::new(12, 4)`                                                 |
| `New(12, 4, WithCauchyMatrix())`                    | `ReedSolomon::with_options(12, 4, &Options::new().matrix(Cauchy))`        |
| `WithLeopardGF`, `WithLeopardGF16`                  | `Options::codec`                                                          |
| `Encode`, `Verify`, `Split`, `Join`                 | the methods of the same name                                              |
| `Reconstruct`, `ReconstructData`, `ReconstructSome` | the methods of the same name, and `rebuild` for buffers of the caller     |
| `EncodeIdx`, `DecodeIdx`                            | the methods of the same name, and `merge_decoded` to join two decodings   |
| `Update`                                            | `update`, which leaves the old data shards as they are                    |
| `NewStream`                                         | `StreamEncoder`, over `std::io::Read` and `std::io::Write`                |
| `WithMaxGoroutines`                                 | `Options::max_threads`; the default is the thread of the caller           |
| `LowLevel.GalMulSlice`, `GalMulSliceXor`            | `Options::kernel`, whose `code` multiplies buffers of the caller          |
| `LowLevel.GF16Mul`, `GF16MulSliceXor`               | `gf65536::multiply`, `gf65536::multiply_slice_add`                        |
| `WithAVX2(false)` and the other instruction sets    | `Options::avx2(false)` and the methods of the other names                 |
| `WithWorkAllocator`, `WithAutoGoroutines`           | none: the crate reuses its buffers, and `max_threads(0)` counts the cores |

The crate needs Rust 1.100 or later and no other crate. Run its tests with `cargo test` in `rust/`.

A call codes fastest where every shard starts on a cache line, which a `Vec<u8>` cannot promise.
`ReedSolomon::alloc_aligned` hands out such shards, and `ReedSolomon::rebuild` rebuilds them in place.
`ReedSolomon::split` starts parity shards of 16 KiB or more on a cache line where the buffer has the room.

The crate runs the generated kernels of the Go package on two platforms, those of the Leopard codecs
included. On every other target it computes in plain Rust.

| Platform                   | Tables of the matrix codec                       |
| -------------------------- | ------------------------------------------------ |
| Linux for arm64            | SVE of 256 bits, NEON with SHA3, NEON without it |
| Linux or Windows for amd64 | GFNI 512-bit, GFNI 256-bit, AVX-512BW, AVX2      |
| every other target         | none                                             |

`cargo xtask lower` writes the machine code into 11 files of the crate, so no assembler or compiler
runs at build time. macOS for amd64 keeps the portable kernel, because a Mach-O object names its
symbols with a leading underscore and the generated labels have none. `with_kernel` takes any kernel.
[docs/lowering.md](docs/lowering.md) describes the files. The hooks that only the tests and the
benchmark of the crate use stay public, are hidden from the documentation, and may change in any
release.

## How it works

Encoding and rebuilding both come down to one operation: a small matrix times the shards, byte by
byte, in GF(2^8). [docs/kernels.md](docs/kernels.md) explains that multiply.

1. **MLIR source.** `kernels/mlir/body.mlir` holds the loop that every kernel shares. Small files
   beside it hold the loads, the stores and the two ways to multiply: `gfni.mlir` and `nibble.mlir`.
2. **Lowering.** `cargo xtask lower` fills in the shape and the target. LLVM compiles the result to
   machine code.
3. **Go assembly.** The Go assembler cannot read LLVM output. The tool therefore writes the machine
   code as bytes into a Go assembly file, with a small glue function that Go can call.
   [docs/lowering.md](docs/lowering.md) describes these steps.
4. **Dispatch.** `go/` holds one table of kernels per set of CPU features. `New` finds the table of
   the CPU and the kernel of the shape. A shape without its own kernel runs as groups of smaller
   kernels.
5. **Checks.** `cargo xtask lower --check` proves that the committed files match the sources. The
   tests compare every kernel byte by byte with a plain Go multiply, and the package with answers
   that upstream recorded. [docs/testing.md](docs/testing.md) describes the tests.

```
kernels/mlir/*.mlir  ->  cargo xtask lower  ->  MLIR and LLVM tools  ->  machine code
                                                                     |
go/galois_gf256_*.s  <-  machine code as bytes, plus glue  <---------+
        |
New  ->  dispatch table (CPU features, shape)  ->  kernel
```

## Repository layout

| Path                | Holds                                                             |
| ------------------- | ----------------------------------------------------------------- |
| `go/`               | the Go package: the upstream API, the generated kernels, dispatch |
| `rust/reedsolomon/` | the Rust codec                                                    |
| `rust/xtask/`       | the developer tool, run as `cargo xtask`                          |
| `kernels/mlir/`     | the kernel sources                                                |
| `kernels/rows/`     | the dispatch tables: which kernel codes which shape               |
| `kernels/nets/`     | XOR networks that a search found                                  |
| `docs/`             | the reference documents listed below                              |
| `COMPARISON.md`     | the kernels and the speed of `go/` against upstream               |

## Change the kernels

A change to a kernel needs Go, Rust and the LLVM and MLIR tools. LLVM 23.1.6 and 23.1.7 write the
committed bytes. Run these commands from `rust/`:

    cargo xtask lower                    # writes the generated files into go/
    cargo xtask lower --check            # fails when go/ differs from the sources
    cargo xtask test                     # checks the Rust workspace
    cargo xtask test --out ../go         # checks the Go package
    cargo xtask bench --base upstream    # times go/ against upstream

[docs/xtask.md](docs/xtask.md) describes every command, and the steps to change a kernel or add a
shape.

One rule holds for all code here: no program reads or sets an environment variable. A flag, a file
or an argument carries every setting. [docs/xtask.md](docs/xtask.md) lists the exceptions, and
[docs/code-style.md](docs/code-style.md) holds the other rules for the code.

## Documents

| Document                                 | Explains                                                           |
| ---------------------------------------- | ------------------------------------------------------------------ |
| [docs/terms.md](docs/terms.md)           | the terms that the documents use                                   |
| [docs/workload.md](docs/workload.md)     | the MinIO block path that the kernels are tuned for                |
| [docs/kernels.md](docs/kernels.md)       | what a kernel computes, the two GF(2^8) families, kernel names     |
| [docs/lowering.md](docs/lowering.md)     | the MLIR sources, and how `lower` turns them into Go assembly      |
| [docs/dispatch.md](docs/dispatch.md)     | which kernel a call runs, and what still runs the portable code    |
| [docs/nets.md](docs/nets.md)             | the XOR networks in `kernels/nets/` and the search that finds them |
| [docs/leopard.md](docs/leopard.md)       | the Leopard codecs and their kernels                               |
| [docs/testing.md](docs/testing.md)       | the checks, and the record files that the tests replay             |
| [docs/xtask.md](docs/xtask.md)           | the commands of the tool, and how to change a kernel               |
| [docs/code-style.md](docs/code-style.md) | the rules for the code, and the checks that hold them              |
| [COMPARISON.md](COMPARISON.md)           | the kernels of `go/` against those of upstream, with speed         |

## License

MIT, see [LICENSE](LICENSE). It names Klaus Post and Backblaze for the upstream package, and
Henk-Jan Lebbink and MinIO, Inc. for the work of this repository.
