//! The benchmark of the path MinIO takes for one block of an object.
//!
//! MinIO encodes an object one 1 MiB block at a time. It reads a block into one reused buffer whose capacity
//! is 2 MiB + 16 and cuts that buffer into the shards of the shape. MinIO encodes the parity shards into the
//! room the buffer still has. This file times exactly that, for 8+4 and 12+4, on one thread, and counts the
//! bytes of all shards of the block, as `BenchmarkGF256Block` of the Go package does. The numbers are the
//! baseline that a faster kernel has to beat.
//!
//! Every timed case runs with two kernels out of one binary. The first is the portable kernel, and the second
//! is the kernel that [`ReedSolomon::new`] starts with. On a Linux system for arm64, and on a Linux or
//! Windows system for amd64, that default kernel is the one that runs the machine code `cargo xtask lower`
//! wrote. The benchmark of a case carries the name of its kernel. One run therefore times both kernels over
//! the same buffer and the same bytes, and the rows of one shape differ in nothing but the kernel.
//!
//! The file also times the build of a codec, which is the coding matrix and its inverse, and the
//! rebuild of a block that lost shards.
//!
//! Run it with `cargo xtask bench`. The two kernels of one case come out under two names: `table` and the
//! name of the generated kernel. A filter that names a case selects both of its rows.

#[path = "../tests/common/mod.rs"]
mod common;

use std::hint::black_box;

use common::{fnv1a, Rand};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use reedsolomon::{MatrixKind, ReedSolomon, TableKernel};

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

/// One rebuild case. The name is the name that `BenchmarkReconstruct` of the Go package gives the lost shard
/// set. `parity_too` says whether the case loses a parity shard beside its data shard and asks for every
/// shard back.
struct Case {
    name: &'static str,
    parity_too: bool,
}

/// The rebuild cases of the timed group, under the names of the Go package.
///
/// - `data1` loses one data shard and is rebuilt by `reconstruct_data`.
/// - `heal2` loses that shard and the first parity shard and is rebuilt by `reconstruct`.
const CASES: [Case; 2] = [
    Case {
        name: "data1",
        parity_too: false,
    },
    Case {
        name: "heal2",
        parity_too: true,
    },
];

/// The codecs of a shape that the timed cases run: the portable kernel, and the kernel that
/// [`ReedSolomon::new`] starts with. A target whose default kernel is the portable kernel yields one
/// codec, because a row of a case that only repeats another row measures nothing.
fn codecs(data: usize, parity: usize) -> Vec<ReedSolomon> {
    let portable =
        ReedSolomon::with_kernel(data, parity, MatrixKind::Vandermonde, Box::new(TableKernel))
            .expect("the shape builds");
    let mut out = vec![portable];
    let default = ReedSolomon::new(data, parity).expect("the shape builds");
    if default.kernel_name() != out[0].kernel_name() {
        out.push(default);
    }
    out
}

fn criterion_benchmark(c: &mut Criterion) {
    let mut group = c.benchmark_group("minio-block");
    for (data, parity) in SHAPES {
        let shard_size = BLOCK.div_ceil(data);
        group.throughput(Throughput::Bytes((shard_size * (data + parity)) as u64));
        for rs in codecs(data, parity) {
            let name = rs.kernel_name();
            let mut buf = filled_buffer();
            group.bench_function(
                BenchmarkId::new(format!("split-encode/{data}x{parity}"), name),
                |b| {
                    b.iter(|| {
                        let mut shards = rs.split(&mut buf, black_box(BLOCK)).expect("split");
                        rs.encode(&mut shards).expect("encode");
                        black_box(&shards);
                    });
                },
            );
        }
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

    // The rebuild of a block that lost shards, under the two cases that `BenchmarkReconstruct` of the
    // Go package names. The lost shards stay lost between the iterations of a case. Each iteration empties
    // them, which keeps the capacity a rebuild already gave a shard. No iteration pays for an allocation that
    // the call of the codec does not make.
    let mut group = c.benchmark_group("rebuild");
    let (data, parity) = REBUILD_SHAPE;
    let shard_size = BLOCK.div_ceil(data);
    group.throughput(Throughput::Bytes((shard_size * (data + parity)) as u64));
    let mut gen = Rand {
        state: fnv1a(b"minio-rebuild-benchmark"),
    };
    for case in CASES {
        let lost: Vec<usize> = if case.parity_too {
            vec![0, data]
        } else {
            vec![0]
        };
        let data_only = !case.parity_too;
        for rs in codecs(data, parity) {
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
            for &index in &lost {
                shards[index] = None;
            }
            let name = rs.kernel_name();
            group.bench_function(
                BenchmarkId::new(
                    format!("reconstruct/{data}x{parity}"),
                    format!("{}-{name}", case.name),
                ),
                |b| {
                    b.iter(|| {
                        for &index in &lost {
                            if let Some(shard) = &mut shards[index] {
                                shard.clear();
                            }
                        }
                        if data_only {
                            rs.reconstruct_data(&mut shards).expect("reconstruct_data");
                        } else {
                            rs.reconstruct(&mut shards).expect("reconstruct");
                        }
                        black_box(&shards);
                    });
                },
            );
        }
    }
    group.finish();
}

/// Fills the reuse buffer once with the bytes of a block. Every iteration of a benchmark therefore encodes
/// the same block, and the bytes below the block are those of the block before it.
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
