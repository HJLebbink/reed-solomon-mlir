# Tests and record files

The tests hold `go/` and the Rust crate to the bytes that upstream writes. This document lists the
checks, the record files that the tests replay, and how to write a record file again.

## The checks

Run these commands from `rust/`:

| Command                               | What it checks                                                                                                              |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `cargo xtask test --out ../go`        | gofmt, go vet, the short tests of the Go package, the same tests under the tags `noasm` and `nopshufb`, and `lower --check` |
| `cargo xtask test --out ../go --full` | the same, with the whole test suite                                                                                         |
| `cargo xtask test`                    | `cargo fmt --check`, `cargo clippy` and `cargo test` of the Rust workspace                                                  |
| `cargo xtask lower --check`           | that the generated files in `go/` and the crate match the MLIR sources                                                      |

`cargo xtask test` stops at the first check that fails. The tests of `go/` check the package in
three ways:

- They run every row of every dispatch table and compare its output byte by byte with the portable
  kernel.
- They replay the record files below, which hold what upstream answered.
- They read the vector file of the Rust crate, so both codecs agree on the same bytes.

## Record files

A record file holds the answers of upstream to a fixed set of calls. A test of `go/` makes the same
calls and compares the answers. A change to a kernel never rewrites a record file.

The paths below are relative to `go/testdata/`. Each file sits beside the writer that produced it.

| Record file             | Holds the answers of                                                  | Writer                        | Shared file                   | Flag                |
| ----------------------- | --------------------------------------------------------------------- | ----------------------------- | ----------------------------- | ------------------- |
| `rs_api.bin`            | every API method, five shapes and sizes                               | `rs_api_writer_test.go`       | `rs_api_shared_test.go`       | `-rs-api`           |
| `rs_options.bin`        | the same calls under the matrix, goroutine and split options of `New` | `rs_options_writer_test.go`   | `rs_options_shared_test.go`   | `-rs-options`       |
| `rs_stream.bin`         | the stream encoder                                                    | `rs_stream_writer_test.go`    | `rs_stream_shared_test.go`    | `-rs-stream`        |
| `minio_shapes.bin`      | encode and rebuild of the 64 MinIO shapes                             | `minio_shapes_writer_test.go` | `minio_shapes_shared_test.go` | `-minio-shapes`     |
| `lowlevel/records.bin`  | `GalMulSlice`, `GalMulSliceXor` and `Inv`                             | `lowlevel_records_test.go`    | none                          | `-lowlevel-records` |
| `leopard_api.bin`       | the API of the two Leopard codecs                                     | `leopard_api_writer_test.go`  | `leopard_api_shared_test.go`  | `-leopard-api`      |
| `leopard16/vectors.bin` | the Leopard codec of GF(2^16)                                         | `writer_test.go`              | none                          | `-leo16-vectors`    |
| `leopard8/records.bin`  | the Leopard codec of GF(2^8)                                          | `leopard8_vectors_test.go`    | none                          | `-leopard8-vectors` |

The tests that replay them:

| Record file             | Replay                       |
| ----------------------- | ---------------------------- |
| `rs_api.bin`            | `api_replay_test.go`         |
| `rs_options.bin`        | `options_replay_test.go`     |
| `rs_stream.bin`         | `stream_replay_test.go`      |
| `minio_shapes.bin`      | `minio_shapes_test.go`       |
| `lowlevel/records.bin`  | `lowlevel_test.go`           |
| `leopard_api.bin`       | `leopard_api_replay_test.go` |
| `leopard16/vectors.bin` | `leopard16_vectors_test.go`  |
| `leopard8/records.bin`  | `leopard8_test.go`           |

## Write a record file again

Every writer is a Go test of the upstream package. It runs inside a writable copy of upstream at
the commit that the tool pins. Some writers share their cases and calls with the test that replays
them. That shared half is one file in `go/`, the Shared file of the table, and it must sit beside
the writer in the copy.

These two commands write `minio_shapes.bin`. `<copy>` is the copy of upstream, and `<path>` is the
file to write:

    cp go/testdata/minio_shapes_writer_test.go go/minio_shapes_shared_test.go <copy>/
    cd <copy> && go test -run TestWriteMinIOShapeRecords -count=1 -v . -args -minio-shapes=<path>

The other files follow the same steps, with the writer, the shared file and the flag of their row.
A writer without a shared file goes into the copy alone. A plain `go test` names no path, so a
normal run of a writer skips and writes nothing.

## The tests of the Rust crate

`cargo test` in `rust/` runs the unit tests of `xtask` and nine test files of
`rust/reedsolomon/tests/`.

| File             | Checks                                                                                                                        |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `vectors.rs`     | the encode and the rebuild of every case of `testdata/vectors.bin`, byte for byte up to 512 bytes and by SHA-256 digest above |
| `properties.rs`  | the round trips of the 12 shapes of its list, the errors, the layout `split` gives, and the kernel `new` picks                |
| `kernels.rs`     | every row and every kernel pair of both NEON dispatch tables against the portable kernel                                      |
| `kernels_x86.rs` | every row, kernel pair and masked tail of the four amd64 tables against the portable kernel                                   |
| `options.rs`     | every option and every partial call against `go/testdata/rs_options.bin`, which holds the answers of upstream                 |
| `partial.rs`     | `encode_idx`, `decode_idx`, `update` and calls on several threads against one call over the whole block                       |
| `stream.rs`      | the stream codec against the codec in memory, and its answers to readers and writers that fail                                |
| `leopard.rs`     | which codec a shape gets, and every call of a block on the Leopard codecs                                                     |
| `cpu.rs`         | the table that the crate picks on a CPU of amd64 against the gate of the package                                              |

The unit tests of the Leopard codecs stand beside the code. They replay the records of upstream in
`go/testdata/`. The dev profile takes every record of a block up to 32 KiB and one in 16 of the larger
ones. `cargo test --release` takes them all.

`kernels.rs` runs on arm64 only, because the machine code it calls exists on no other target. It
logs the rows and the pairs it checked per table, and how many of those codings reached a kernel of
the table.

`kernels_x86.rs` runs on x86-64 only, for the same reason. The file logs the same counts per table,
and the log names the build that coded every call, one of these four:

- the block loop of the kernel alone;
- the block loop and the masked kernel of the row;
- the masked kernel alone;
- the portable kernel alone.

The two smallest
sizes are below one pass of every block loop that is wider than they are. There the masked kernel of
the row codes the whole call, or the portable kernel does when the row has none. `cpu.rs` reads
CPUID and XGETBV the way `go/galois_cpu_amd64.go` does and compares the table at the head of the
order of preference with the one the crate chose, naming both.

## The vector file of the Rust crate

`rust/reedsolomon/testdata/vectors.bin` holds what upstream computes for the encode and rebuild
cases of the crate. `cargo xtask vectors` writes it again. [xtask.md](xtask.md) describes the
command.
