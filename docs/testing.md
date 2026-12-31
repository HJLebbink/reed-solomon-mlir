# Tests and record files

The tests hold `go/` and the Rust crate to the bytes that upstream writes. This document lists the
checks, the record files that the tests replay, and how to write a record file again.

## The checks

Run these commands from `rust/`:

| Command                        | What it checks                                                                                        |
| ------------------------------ | ----------------------------------------------------------------------------------------------------- |
| `cargo xtask test --out ../go` | gofmt, go vet, the tests of the Go package, the same tests under the tag `noasm`, and `lower --check` |
| `cargo xtask test`             | `cargo fmt --check`, `cargo clippy` and `cargo test` of the Rust workspace                            |
| `cargo xtask lower --check`    | that the generated files in `go/` and the crate match the MLIR sources                                |

`cargo xtask test` stops at the first check that fails. The tests of `go/` check the package in
three ways:

- They run every row of every dispatch table and compare its output byte by byte with the portable
  kernel.
- They replay the record files below, which hold what upstream answered.
- They read the vector file of the Rust crate, so both codecs agree on the same bytes.

## Record files

A record file holds the answers of upstream to a fixed set of calls. A test of `go/` makes the same
calls and compares the answers. A change to a kernel never rewrites a record file.

One test file makes the calls of one record file. The record files are in `go/testdata/`, except for
the last one, and the test files are in `go/`.

| Record file                             | Holds the answers of                                                  | Test file                     | Test                    | Flag                |
| --------------------------------------- | --------------------------------------------------------------------- | ----------------------------- | ----------------------- | ------------------- |
| `rs_api.sum`                            | every API method, five shapes and sizes                               | `rs_api_shared_test.go`       | `TestRSAPIRecords`      | `-records`          |
| `rs_options.bin`                        | the same calls under the matrix, goroutine and split options of `New` | `rs_options_shared_test.go`   | `TestRSOptionsRecords`  | `-rs-options`       |
| `rs_stream.sum`                         | the stream encoder                                                    | `rs_stream_shared_test.go`    | `TestRSStreamRecords`   | `-records`          |
| `minio_shapes.sum`                      | encode and rebuild of the 64 MinIO shapes                             | `minio_shapes_shared_test.go` | `TestMinIOShapeRecords` | `-records`          |
| `lowlevel.sum`                          | `GalMulSlice`, `GalMulSliceXor` and `Inv`                             | `lowlevel_shared_test.go`     | `TestLowLevelRecords`   | `-records`          |
| `leopard_api.bin`                       | the API of the two Leopard codecs                                     | `leopard_api_shared_test.go`  | `TestLeopardAPIRecords` | `-leopard-api`      |
| `leopard16/vectors.bin`                 | the Leopard codec of GF(2^16)                                         | `leopard16_shared_test.go`    | `TestLeopard16Records`  | `-leo16-vectors`    |
| `leopard8/records.bin`                  | the Leopard codec of GF(2^8)                                          | `leopard8_shared_test.go`     | `TestLeopard8Records`   | `-leopard8-vectors` |
| `rust/reedsolomon/testdata/vectors.bin` | the encode and rebuild cases of the Rust crate                        | `vectors_test.go`             | `TestRSVectors`         | `-rs-vectors`       |

A file that ends in `.sum` holds 8 bytes of a digest per call. A test that fails names the call, not the bytes
that differ. The Rust tests read the other files, so those hold the
answers themselves.

## Write a record file again

The same test writes the record file when it runs inside a writable copy of upstream, at the commit
that the tool pins, and its flag names a file. The flag
`-records` names the directory that gets the file. These files go into that copy:

- the test file of the table;
- `go/record_shared_test.go`, which holds the helpers of all record files;
- for a Leopard codec, `upstream_test.go` beside its record file, which holds the names that upstream
  gives to the internals the test reads.

These two commands write `minio_shapes.sum`. `<copy>` is the copy of upstream, and `<dir>` is the
directory of the new file:

    cp go/minio_shapes_shared_test.go go/record_shared_test.go <copy>/
    cd <copy> && go test -run TestMinIOShapeRecords -count=1 -v . -args -records=<dir>

## The tests of the Rust crate

`cargo test` in `rust/` runs the unit tests of `xtask` and six test files of
`rust/reedsolomon/tests/`.

| File            | Checks                                                                                                                        |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `vectors.rs`    | the encode and the rebuild of every case of `testdata/vectors.bin`, byte for byte up to 512 bytes and by SHA-256 digest above |
| `properties.rs` | the layout that `split` gives, `join`, and the errors of a list or a shape that does not fit                                  |
| `options.rs`    | every option and every partial call against `go/testdata/rs_options.bin`, which holds the answers of upstream                 |
| `partial.rs`    | `encode_idx`, `decode_idx`, `update` and calls on several threads against one call over the whole block                       |
| `stream.rs`     | the stream codec against the codec in memory, and its answers to readers and writers that fail                                |
| `leopard.rs`    | which codec a shape gets, and every call of a block on the Leopard codecs                                                     |

The unit tests of the kernels stand beside the code. `src/machine/tests.rs` runs every row and every
kernel pair of the dispatch tables that the CPU has against the portable kernel. The unit tests of the
Leopard codecs replay the records of upstream in `go/testdata/`.
