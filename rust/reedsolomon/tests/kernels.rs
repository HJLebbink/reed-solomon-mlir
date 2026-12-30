//! A whole block on every table of machine code that the CPU runs, against the portable kernel.

#![cfg(any(
    all(target_arch = "aarch64", target_os = "linux"),
    all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )
))]

mod common;

use common::{Rand, fnv1a};
#[cfg(target_arch = "aarch64")]
use reedsolomon::neon::{NeonKernel as Generated, Table};
#[cfg(target_arch = "x86_64")]
use reedsolomon::x86::{Table, X86Kernel as Generated};
use reedsolomon::{Options, ReedSolomon, TableKernel};

/// The size of the block of the codec test, in bytes.
const BLOCK: usize = 1 << 20;

/// The shapes of the codec test: the two that a storage server encodes.
const SHAPES: [(usize, usize); 2] = [(8, 4), (12, 4)];

/// The invariant this guards: the generated machine code of every table the CPU runs gives the same bytes as the
/// portable kernel. Both the encode of a 1 MiB block and the rebuild of one lost data shard of it are checked.
#[test]
fn a_mebiblock_encodes_and_rebuilds_like_the_portable_kernel() {
    let mut random = Rand {
        state: fnv1a(b"mebiblock of the block path"),
    };
    let payload = random.bytes(BLOCK);
    for (data, parity) in SHAPES {
        let portable =
            ReedSolomon::with_kernel(data, parity, &Options::new(), Box::new(TableKernel))
                .expect("the shape builds");
        let want = encode_of(&portable, &payload);

        for table in Table::ALL.into_iter().filter(|table| table.ready()) {
            let kernel = Box::new(Generated::pinned(table));
            let rs = ReedSolomon::with_kernel(data, parity, &Options::new(), kernel)
                .expect("the shape builds");
            let at = format!(
                "{} block of {data}+{parity}, table {table:?}",
                rs.kernel_name()
            );

            let got = encode_of(&rs, &payload);
            assert!(
                got == want,
                "{at}: the parity is not that of the portable kernel"
            );

            let mut lost = common::without(&want, &[0]);
            rs.reconstruct_data(&mut lost).expect("rebuild");
            assert!(
                lost[0].as_deref() == Some(want[0].as_slice()),
                "{at}: the rebuild of data shard 0 is not the shard the block held"
            );
            eprintln!("ok {at}: {BLOCK} bytes encoded and data shard 0 rebuilt");
        }
    }
}

/// The shards of an encode of `payload` by `rs`, the data shards followed by the parity shards.
fn encode_of(rs: &ReedSolomon, payload: &[u8]) -> Vec<Vec<u8>> {
    let mut buf = vec![0u8; rs.split_buffer_len(payload.len())];
    buf[..payload.len()].copy_from_slice(payload);
    let mut shards = rs.split(&mut buf, payload.len()).expect("split");
    rs.encode(&mut shards).expect("encode");
    shards.iter().map(|shard| shard.to_vec()).collect()
}
