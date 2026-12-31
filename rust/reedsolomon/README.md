# reed-solomon-mlir

Fast Reed-Solomon erasure coding, with SIMD kernels for x86-64 and arm64.

A codec cuts a block into data shards and adds parity shards. Any shards of the block, as many as it has
data shards, give the whole block back.

```rust
use reed_solomon_mlir::ReedSolomon;

let (data, parity) = (4, 2);
let rs = ReedSolomon::new(data, parity).unwrap();
let block = vec![7u8; 4096];

// One buffer for the block and its parity, as a caller that reuses its buffer does.
let mut buf = vec![0u8; rs.split_buffer_len(block.len())];
buf[..block.len()].copy_from_slice(&block);
let mut shards = rs.split(&mut buf, block.len()).unwrap();
rs.encode(&mut shards).unwrap();
assert!(rs.verify(&shards.iter().map(|s| &s[..]).collect::<Vec<_>>()).unwrap());
```

- `ReedSolomon` codes shards in memory, and `StreamEncoder` codes shards behind readers and writers.
- `Options` chooses the coding matrix, the Leopard codecs for more than 256 shards, the threads of a
  call and the instruction sets.
- `gf256` and `gf65536` hold the arithmetic of the two fields.

The crate needs no other crate, no assembler and no C compiler.

## The same bytes as in Go

The shards hold the same bytes as those of the Go package `github.com/klauspost/reedsolomon`. A reader
written in Rust can therefore decode an object that MinIO encoded with that package. The tests compare the
crate with records that the package wrote.

## Platforms

On Linux for arm64, and on Linux and Windows for x86-64, the codecs run generated machine code for AVX2,
AVX-512, GFNI, NEON and SVE of 256 bits. On every other target, macOS included, they compute in plain Rust,
which is 10 to 80 times slower.

The machine code comes from MLIR sources in the
[repository](https://github.com/HJLebbink/reed-solomon-mlir), which also describes how to build it again.
