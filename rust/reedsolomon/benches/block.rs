//! The benchmark of the path MinIO takes for one block of an object.
//!
//! MinIO encodes an object one 1 MiB block at a time. It reads a block into one reused buffer whose
//! capacity is 2 MiB + 16, cuts that buffer into the shards of the shape, and encodes the parity
//! shards into the room the buffer still has. This file times exactly that, for 8+4 and 12+4, on one
//! thread, and counts the bytes of all shards of the block, as `BenchmarkGF256Block` of the Go
//! package does. The numbers are the baseline that a faster kernel has to beat.
//!
//! The file also times the build of a codec, which is the coding matrix and its inverse, and one
//! rebuild of a block that lost one data shard and one parity shard.
//!
//! Run it with `cargo bench --package reedsolomon`.

#[path = "../tests/common/mod.rs"]
mod common;

use std::hint::black_box;

use common::{fnv1a, Rand};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use reedsolomon::ReedSolomon;

/// The size of one block of an object, in bytes.
const BLOCK: usize = 1 << 20;

/// The capacity of the buffer MinIO reuses for every block, in bytes.
const BUFFER: usize = 2 * BLOCK + 16;

/// The shapes that encode a block: the two that a storage server uses.
const SHAPES: [(usize, usize); 2] = [(8, 4), (12, 4)];

/// The shapes whose build is timed: the two of a storage server and the largest shape of the field.
const BUILD_SHAPES: [(usize, usize); 3] = [(8, 4), (12, 4), (200, 56)];

/// The shape whose rebuild is timed.
const REBUILD_SHAPE: (usize, usize) = (12, 4);

fn criterion_benchmark(c: &mut Criterion) {
    let mut group = c.benchmark_group("minio-block");
    for (data, parity) in SHAPES {
        let rs = ReedSolomon::new(data, parity).expect("the shape builds");
        let shard_size = BLOCK.div_ceil(data);
        group.throughput(Throughput::Bytes((shard_size * (data + parity)) as u64));
        group.bench_function(
            BenchmarkId::new("split-encode", format!("{data}x{parity}")),
            |b| {
                let mut buf = filled_buffer();
                b.iter(|| {
                    let mut shards = rs.split(&mut buf, black_box(BLOCK)).expect("split");
                    rs.encode(&mut shards).expect("encode");
                    black_box(&shards);
                });
            },
        );
    }
    group.finish();

    // The build of a codec: the Vandermonde matrix, the inverse of its top square, and the product
    // that scales the matrix by that inverse.
    let mut group = c.benchmark_group("build");
    for (data, parity) in BUILD_SHAPES {
        group.bench_function(BenchmarkId::new("new", format!("{data}x{parity}")), |b| {
            b.iter(|| {
                ReedSolomon::new(black_box(data), black_box(parity)).expect("the shape builds")
            });
        });
    }
    group.finish();

    // One rebuild of a block that lost one data shard and one parity shard: the decoder of the
    // present shards, the row of the lost data shard, and the parity row folded through that
    // decoder. The lost shards stay missing between the iterations, so every iteration rebuilds
    // both of them.
    let mut group = c.benchmark_group("rebuild");
    let (data, parity) = REBUILD_SHAPE;
    let rs = ReedSolomon::new(data, parity).expect("the shape builds");
    let shard_size = BLOCK.div_ceil(data);
    let mut gen = Rand {
        state: fnv1a(b"minio-rebuild-benchmark"),
    };
    let mut block: Vec<Vec<u8>> = (0..data)
        .map(|_| {
            let mut shard = vec![0u8; shard_size];
            gen.fill(&mut shard);
            shard
        })
        .collect();
    block.extend((0..parity).map(|_| vec![0u8; shard_size]));
    let mut views: Vec<&mut [u8]> = block.iter_mut().map(|shard| &mut shard[..]).collect();
    rs.encode(&mut views).expect("encode");
    let mut shards: Vec<Option<Vec<u8>>> = block.into_iter().map(Some).collect();
    let lost = [0usize, data];
    for &index in &lost {
        shards[index] = None;
    }
    group.throughput(Throughput::Bytes((shard_size * (data + parity)) as u64));
    group.bench_function(
        BenchmarkId::new("reconstruct", format!("{data}x{parity}")),
        |b| {
            b.iter(|| {
                for &index in &lost {
                    shards[index] = None;
                }
                rs.reconstruct(&mut shards).expect("reconstruct");
                black_box(&shards);
            });
        },
    );
    group.finish();
}

/// Fills the reuse buffer once with the bytes of a block, so that every iteration of a benchmark
/// encodes the same block and the bytes below the block are those of the block before it.
fn filled_buffer() -> Vec<u8> {
    let mut buf = vec![0u8; BUFFER];
    let mut gen = Rand {
        state: fnv1a(b"minio-block-benchmark"),
    };
    gen.fill(&mut buf[..BLOCK]);
    buf
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
