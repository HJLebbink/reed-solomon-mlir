//! Times the block path of MinIO on one thread, with and without machine code. MinIO reads each block of 1 MiB into the
//! same buffer, which has 1 MiB and 16 bytes more. `split` puts the parity there. The throughput counts all shards of
//! the block, as in the benchmarks of the Go package.
//!
//! It also times the build of a codec and the rebuild of a block.
//!
//! Run it with `cargo bench` in `rust/`. The name of a row ends in the name of its kernel, which is `table` for the one
//! without machine code.

#[path = "../tests/common/mod.rs"]
mod common;

use std::hint::black_box;

use common::{Rand, fnv1a};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use reed_solomon_mlir::{Options, ReedSolomon, TableKernel};

const BLOCK: usize = 1 << 20;

/// The buffer that MinIO uses again for every block.
const BUFFER: usize = 2 * BLOCK + 16;

/// The two shapes that MinIO uses most.
const SHAPES: [(usize, usize); 2] = [(8, 4), (12, 4)];

/// The widest shape shows how the time grows.
const BUILD_SHAPES: [(usize, usize); 3] = [(8, 4), (12, 4), (200, 56)];

const REBUILD_SHAPE: (usize, usize) = (12, 4);

/// A loss, under the name that it has in `BenchmarkReconstruct` of the Go package. `parity_too` adds a parity shard to
/// it.
struct Case {
    name: &'static str,
    parity_too: bool,
}

/// `data1` loses a data shard, and `heal2` loses a parity shard too.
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

/// The codec without machine code and the default one. They are the same on a target without machine code, which gets
/// one row.
fn codecs(data: usize, parity: usize) -> Vec<ReedSolomon> {
    let portable = ReedSolomon::with_kernel(data, parity, &Options::new(), Box::new(TableKernel))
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

    // The build of a codec is mostly the computation of its matrix.
    let mut group = c.benchmark_group("build");
    for (data, parity) in BUILD_SHAPES {
        group.bench_function(BenchmarkId::new("new", format!("{data}x{parity}")), |b| {
            b.iter(|| {
                ReedSolomon::new(black_box(data), black_box(parity)).expect("the shape builds")
            });
        });
    }
    group.finish();

    // Each iteration empties the lost shards but keeps their capacity, so that the row does not time an allocation.
    let mut group = c.benchmark_group("rebuild");
    let (data, parity) = REBUILD_SHAPE;
    let shard_size = BLOCK.div_ceil(data);
    group.throughput(Throughput::Bytes((shard_size * (data + parity)) as u64));
    let mut random = Rand {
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
                    random.fill(&mut shard);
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

/// The bytes behind the block are not zeros, as in a buffer that is used again.
fn filled_buffer() -> Vec<u8> {
    let mut buf = vec![0u8; BUFFER];
    let mut random = Rand {
        state: fnv1a(b"minio-block-benchmark"),
    };
    random.fill(&mut buf[..BLOCK]);
    buf
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
