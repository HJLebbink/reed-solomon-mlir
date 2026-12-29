//! The checks that the tests of the generated kernels of both architectures share.
//!
//! - One call coded by the machine code and by the portable kernel.
//! - The calls around one pass of a block loop, on shards that start at odd addresses.
//! - One block encoded and rebuilt by a codec of each.
//!
//! Only `kernels.rs` and `kernels_x86.rs` include this file, each with a `#[path]` attribute, because the
//! other files that include `common` use none of it.

use crate::common::{fnv1a, Rand};
#[cfg(target_arch = "aarch64")]
use reedsolomon::neon::Ran;
#[cfg(target_arch = "x86_64")]
use reedsolomon::x86::Ran;
use reedsolomon::{Kernel, Options, ReedSolomon, TableKernel};

/// The count of bytes of every shard of a coding that a row or a pair is checked at. The two smallest
/// counts lie below the block loop of every kernel whose loop is wider than they are. In that case a
/// masked kernel of a row codes the call alone. Where the row has no masked kernel, the portable
/// kernel codes the call.
pub const SIZES: [usize; 6] = [1, 63, 4096, 4133, 87382, 131072];

/// The size of the block of the codec test, in bytes.
const BLOCK: usize = 1 << 20;

/// The shapes of the codec test: the two that a storage server encodes.
const SHAPES: [(usize, usize); 2] = [(8, 4), (12, 4)];

/// The build that has to code a call of `width` bytes. `bytes` is the count one pass of the block loop
/// covers, and `tail` says whether the row has a masked kernel for the form of the call.
///
/// The block loop codes the whole passes. The masked kernel codes the bytes they leave, or the whole call
/// when it is shorter than one pass. Without a masked kernel, the portable kernel codes those bytes.
pub fn expected(width: usize, bytes: usize, tail: bool) -> Ran {
    let whole = width & !(bytes - 1);
    match whole {
        0 if tail => Ran::TailOnly,
        0 => Ran::NoKernel,
        left if left < width && tail => Ran::KernelAndTail,
        _ => Ran::Kernel,
    }
}

/// Codes one call with the portable kernel and with the machine code that `generated` names. It requires the
/// two lists of outputs to be equal byte for byte, and `generated` to report `expect`.
///
/// `inputs` holds the shards the coding reads. `start` holds the bytes every output starts with, so both
/// kernels see the same bytes in both forms of the outputs. `at` names the call in a failure message.
pub fn compare(
    at: &str,
    coefs: &[u8],
    inputs: &[Vec<u8>],
    start: &[Vec<u8>],
    clear: bool,
    expect: Ran,
    generated: impl FnOnce(&[&[u8]], &mut [&mut [u8]]) -> Ran,
) -> Ran {
    let views: Vec<&[u8]> = inputs.iter().map(|shard| &shard[..]).collect();

    let mut want: Vec<Vec<u8>> = start.to_vec();
    let mut want_out: Vec<&mut [u8]> = want.iter_mut().map(|shard| &mut shard[..]).collect();
    TableKernel.code(coefs, &views, &mut want_out, clear);
    drop(want_out);

    let mut have: Vec<Vec<u8>> = start.to_vec();
    let mut have_out: Vec<&mut [u8]> = have.iter_mut().map(|shard| &mut shard[..]).collect();
    let ran = generated(&views, &mut have_out);
    drop(have_out);

    assert_eq!(ran, expect, "{at}: the call was coded by something else");
    for (index, (want, have)) in want.iter().zip(&have).enumerate() {
        assert!(want == have, "{at}: output {index} differs");
    }
    ran
}

/// The bytes on either side of a shard of [`compare_around_a_pass`] that no kernel may change.
const GUARD: usize = 64;

/// Codes calls of `inputs` by `outputs` shards whose lengths stand around one pass of `bytes` bytes, with
/// the portable kernel and with the machine code that `generated` names. Every shard starts at an odd
/// address of its own. Every byte has to match, those next to the outputs too.
///
/// `coefs` holds the coefficients of the call, and `clear` picks its form. `at` names the kernel in a
/// failure message.
pub fn compare_around_a_pass(
    at: &str,
    (inputs, outputs, bytes): (usize, usize, usize),
    coefs: &[u8],
    clear: bool,
    gen: &mut Rand,
    generated: impl Fn(&[&[u8]], &mut [&mut [u8]]) -> Ran,
) {
    for size in [
        bytes - 1,
        bytes,
        bytes + 1,
        2 * bytes - 1,
        2 * bytes,
        3 * bytes + 1,
    ] {
        // Shard `index` starts at an odd offset below 64 inside its guard.
        let range = |index: usize| {
            let start = GUARD + (2 * index + 1) % 64;
            start..start + size
        };
        let sources = shards(inputs, 3 * GUARD + size, gen);
        let views: Vec<&[u8]> = sources
            .iter()
            .enumerate()
            .map(|(index, shard)| &shard[range(index)])
            .collect();
        let mut want = shards(outputs, 3 * GUARD + size, gen);
        let mut have = want.clone();
        for (buffers, portable) in [(&mut want, true), (&mut have, false)] {
            let mut out: Vec<&mut [u8]> = buffers
                .iter_mut()
                .enumerate()
                .map(|(index, shard)| &mut shard[range(inputs + index)])
                .collect();
            if portable {
                TableKernel.code(coefs, &views, &mut out, clear);
            } else {
                generated(&views, &mut out);
            }
        }
        assert!(
            want == have,
            "{at}: {size} bytes at odd addresses, clear {clear}"
        );
    }
}

/// Checks that every kernel that `kernels` builds gives the same bytes as the portable kernel. Both the
/// encode of a 1 MiB block and the rebuild of one lost data shard of it are checked. `kernels` names
/// each kernel by its table, and `seed` picks the bytes of the block.
pub fn a_mebiblock_codes_like_the_portable_kernel(
    seed: &[u8],
    kernels: impl Fn() -> Vec<(String, Box<dyn Kernel>)>,
) {
    for (data, parity) in SHAPES {
        let portable =
            ReedSolomon::with_kernel(data, parity, &Options::new(), Box::new(TableKernel))
                .expect("the shape builds");
        let mut gen = Rand { state: fnv1a(seed) };
        let payload = {
            let mut block = vec![0u8; BLOCK];
            gen.fill(&mut block);
            block
        };
        let want = encode_of(&portable, &payload);

        for (table, kernel) in kernels() {
            let rs = ReedSolomon::with_kernel(data, parity, &Options::new(), kernel)
                .expect("the shape builds");
            let at = format!(
                "{} block of {data}+{parity}, table {table}",
                rs.kernel_name()
            );

            let got = encode_of(&rs, &payload);
            assert!(
                got == want,
                "{at}: the parity is not that of the portable kernel"
            );

            let mut lost: Vec<Option<Vec<u8>>> = want.iter().cloned().map(Some).collect();
            lost[0] = None;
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

/// The shards of one call: `count` shards of `size` bytes, drawn by `gen`.
pub fn shards(count: usize, size: usize, gen: &mut Rand) -> Vec<Vec<u8>> {
    (0..count)
        .map(|_| {
            let mut shard = vec![0u8; size];
            gen.fill(&mut shard);
            shard
        })
        .collect()
}

/// `count` coefficients drawn by `gen`.
pub fn random_coefs(gen: &mut Rand, count: usize) -> Vec<u8> {
    let mut coefs = vec![0u8; count];
    gen.fill(&mut coefs);
    coefs
}
