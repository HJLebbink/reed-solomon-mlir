//! A whole block on every table of machine code that the CPU runs, against the portable kernel.

#![cfg(any(
    all(target_arch = "aarch64", target_os = "linux"),
    all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )
))]

mod common;

use common::{Rand, without};
#[cfg(target_arch = "aarch64")]
use reedsolomon::neon::{NeonKernel as Generated, Table};
#[cfg(target_arch = "x86_64")]
use reedsolomon::x86::{Table, X86Kernel as Generated};
use reedsolomon::{Kernel, Options, ReedSolomon, TableKernel};

/// The size of the block, in bytes.
const BLOCK: usize = 1 << 20;

/// The encode of a 1 MiB block and the rebuild of a lost data shard give the bytes of the portable kernel, for the two
/// shapes of a storage server. A codec without options runs machine code where the CPU has a table.
#[test]
fn a_mebiblock_encodes_and_rebuilds_like_the_portable_kernel() {
    let payload = Rand { state: 0x4D1B }.bytes(BLOCK);
    let options = Options::new();
    for (data, parity) in [(8, 4), (12, 4)] {
        let codec = |kernel| ReedSolomon::with_kernel(data, parity, &options, kernel).unwrap();
        let want = encode_of(&codec(Box::new(TableKernel)), &payload);
        for table in Table::ALL.into_iter().filter(|table| table.ready()) {
            let rs = codec(Box::new(Generated::pinned(table)));
            assert!(
                encode_of(&rs, &payload) == want,
                "{table:?} {data}x{parity}"
            );
            let mut lost = without(&want, &[0]);
            rs.reconstruct_data(&mut lost).unwrap();
            assert!(
                lost[0].as_ref() == Some(&want[0]),
                "{table:?} {data}x{parity}"
            );
            let default = ReedSolomon::new(data, parity).unwrap();
            assert_ne!(default.kernel_name(), TableKernel.name());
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
