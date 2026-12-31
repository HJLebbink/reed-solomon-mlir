//! What no record covers: where `split` puts the shards, `join`, and arguments that do not fit.

mod common;

use common::{Rand, refs, views};
use reedsolomon::{CodecKind, Error, MatrixKind, Options, ReedSolomon};

/// The rule for the gaps, written down a second time, so that a mistake in the crate does not hide itself.
const PAGE: usize = 4096;
const SHARD_PAD: usize = PAGE + 64;

/// The least shard length that gets a gap.
const MIN_PADDED: usize = 16 * 1024;

/// `verify` finds one wrong byte in any shard, on every codec.
#[test]
fn verify_is_false_after_a_flipped_byte() {
    for kind in [CodecKind::Auto, CodecKind::Leopard, CodecKind::Leopard16] {
        let rs = ReedSolomon::with_options(5, 3, &Options::new().codec(kind)).unwrap();
        let mut shards = Rand { state: 7 }.shards(8, 70_016);
        rs.encode(&mut views(&mut shards)).unwrap();
        assert_eq!(rs.verify(&refs(&shards)), Ok(true));
        for (index, at) in (0..8).flat_map(|index| [(index, 0), (index, 70_015)]) {
            shards[index][at] ^= 1;
            assert_eq!(
                rs.verify(&refs(&shards)),
                Ok(false),
                "{kind:?} {index} {at}"
            );
            shards[index][at] ^= 1;
        }
    }
}

/// Large parity shards start on a cache line, wherever the buffer starts.
#[test]
fn split_starts_the_parity_shards_on_a_cache_line() {
    for (data, parity, block_len) in [(12, 4, 1usize << 20), (8, 4, 1 << 20), (8, 4, 8 * 16448)] {
        let rs = ReedSolomon::new(data, parity).expect("the shape builds");
        let mut buf = vec![0xA5; rs.split_buffer_len(block_len) + 64];
        for offset in [0, 1, 16, 48, 64] {
            let shards = rs.split(&mut buf[offset..], block_len).expect("split");
            assert_eq!(shards.len(), data + parity);
            for pair in shards.windows(2) {
                assert!(pair[0].as_ptr_range().end <= pair[1].as_ptr());
            }
            for shard in &shards[data..] {
                assert_eq!(shard.as_ptr() as usize % 64, 0);
                assert!(shard.iter().all(|&byte| byte == 0));
            }
        }
        // Without room, there are no gaps.
        let per_shard = block_len.div_ceil(data);
        assert_split_layout(&rs, block_len, (data + parity) * per_shard, 0);
    }
}

/// `spaced_shards` moves the data shards without changing their bytes.
#[test]
fn split_moves_every_shard_apart_on_request() {
    let options = Options::new().spaced_shards(true);
    let rs = ReedSolomon::with_options(8, 4, &options).expect("the shape builds");
    let block_len = (1 << 20) - 5;
    let payload = Rand { state: 7 }.bytes(block_len);
    let mut buf = vec![0xA5; rs.split_buffer_len(block_len)];
    assert_eq!(buf.len(), 12 * (1 << 17) + 11 * SHARD_PAD + 63);
    buf[..block_len].copy_from_slice(&payload);
    let shards = rs.split(&mut buf, block_len).expect("split");
    let lead = shards[7].as_ptr_range().end.align_offset(64);
    for (index, pair) in shards.windows(2).enumerate() {
        let distance = pair[1].as_ptr() as usize - pair[0].as_ptr() as usize;
        let lead = if index == 7 { lead } else { 0 };
        assert_eq!(distance, (1 << 17) + SHARD_PAD + lead);
    }
    assert!(shards[7][(1 << 17) - 5..].iter().all(|&byte| byte == 0));
    assert!(shards[8..].iter().all(|s| s.iter().all(|&byte| byte == 0)));
    let views: Vec<&[u8]> = shards.iter().map(|shard| &shard[..]).collect();
    let mut joined = vec![0u8; block_len];
    rs.join(&mut joined, &views, block_len).expect("join");
    assert!(joined == payload);
}

/// There are no gaps in three cases: without parity, with a shard length that is no multiple of the page size, and in a
/// buffer without room.
#[test]
fn split_keeps_the_shards_back_to_back_without_padding() {
    // The shards have 16 KiB, which would give them gaps. The block is three bytes short, so that `split` has to clear
    // the end of the last data shard.
    let per_shard = MIN_PADDED;
    let block_len = 4 * per_shard - 3;

    // Without parity, there is nothing to move.
    let rs = ReedSolomon::new(4, 0).expect("the shape builds");
    assert_eq!(rs.split_buffer_len(block_len), 4 * per_shard);
    for buf_len in [4 * per_shard, 4 * per_shard + 3 * SHARD_PAD] {
        assert_split_layout(&rs, block_len, buf_len, 0);
    }

    // With parity, there are gaps in a buffer of the length that the crate reports, and none in a shorter one.
    let rs = ReedSolomon::new(4, 2).expect("the shape builds");
    let padded = rs.split_buffer_len(block_len);
    assert_eq!(padded, 6 * per_shard + 2 * SHARD_PAD + 63);
    assert_split_layout(&rs, block_len, padded, SHARD_PAD);
    assert_split_layout(&rs, block_len, 6 * per_shard, 0);

    // A length that is no multiple of the page size needs no gap.
    let block_len = 4 * 1000 - 3;
    assert_eq!(rs.split_buffer_len(block_len), 6 * 1000);
    assert_split_layout(&rs, block_len, 6 * 1000 + 2 * SHARD_PAD, 0);
}

/// Splits a block and checks where every shard is. `gap` is the gap in front of each parity shard, behind the way to
/// the next cache line. The unused end of the data and all parity shards must be zeros, and no other byte may change.
fn assert_split_layout(rs: &ReedSolomon, block_len: usize, buf_len: usize, gap: usize) {
    let (data, parity) = (rs.data_shards(), rs.parity_shards());
    let name = format!("{data}x{parity} block {block_len} buffer {buf_len}");
    let mut rng = Rand {
        state: 0xB10C ^ (data * 256 + parity) as u64,
    };
    let payload = rng.bytes(block_len);

    // A buffer of zeros would hide a byte that `split` forgets to clear.
    let mut buf = vec![0xA5; buf_len];
    buf[..block_len].copy_from_slice(&payload);
    let before = buf.clone();

    let per_shard = block_len.div_ceil(data);
    let last_data = data * per_shard;
    let lead = match gap {
        0 => 0,
        _ => buf[last_data..].as_ptr().align_offset(64),
    };
    let starts: Vec<usize> = (0..data)
        .map(|index| index * per_shard)
        .chain((0..parity).map(|index| last_data + lead + gap + index * (per_shard + gap)))
        .collect();

    {
        let mut shards = rs.split(&mut buf, block_len).expect("split");
        assert_eq!(shards.len(), data + parity, "{name}: shard count");
        for shard in &shards {
            assert_eq!(shard.len(), per_shard, "{name}: shard length");
        }
        let tail = block_len - (data - 1) * per_shard;
        assert!(
            shards[data - 1][tail..].iter().all(|&b| b == 0),
            "{name}: the tail of the last data shard is not zeroed"
        );
        assert!(
            shards[data..]
                .iter()
                .all(|shard| shard.iter().all(|&b| b == 0)),
            "{name}: a parity shard is not zeroed"
        );
        // Each shard gets a value of its own, so that the buffer shows where it is.
        for (index, shard) in shards.iter_mut().enumerate() {
            shard.fill(0x10 + index as u8);
        }
    }

    // The bytes between the shards must not have changed.
    let mut expect = before;
    for (index, &start) in starts.iter().enumerate() {
        let mark = 0x10 + index as u8;
        assert_eq!(
            buf[start..start + per_shard],
            vec![mark; per_shard],
            "{name}: shard {index} is not at offset {start}"
        );
        for byte in &mut expect[start..start + per_shard] {
            *byte = mark;
        }
    }
    assert_eq!(buf, expect, "{name}: split wrote outside its shards");
}

/// `join` returns the block, and its errors say what is missing.
#[test]
fn join_returns_the_block_and_reports_short_input() {
    for (data, parity) in [(1, 0), (1, 4), (4, 4), (17, 3)] {
        let block_len = data * 129 + 7;
        let rs = ReedSolomon::new(data, parity).expect("the shape builds");
        let mut rng = Rand {
            state: 0x1010 ^ (data * 256 + parity) as u64,
        };
        let payload = rng.bytes(block_len);

        let mut buf = vec![0u8; rs.split_buffer_len(block_len)];
        buf[..block_len].copy_from_slice(&payload);
        let shards = rs.split(&mut buf, block_len).expect("split");
        let views: Vec<&[u8]> = shards.iter().map(|shard| &shard[..]).collect();

        let mut out = vec![0u8; block_len];
        assert_eq!(rs.join(&mut out, &views, block_len), Ok(block_len));
        assert_eq!(out, payload, "{data}x{parity} did not join back");

        // The end can be inside a shard.
        let mut head = vec![0u8; block_len / 2];
        let written = rs
            .join(&mut head, &views, block_len / 2)
            .expect("short join");
        assert_eq!(written, block_len / 2);
        assert_eq!(head, payload[..block_len / 2]);

        assert_eq!(
            rs.join(&mut out, &views[..data - 1], block_len),
            Err(Error::TooFewShards)
        );
        // An empty shard is a missing one.
        let mut lost = views.clone();
        lost[0] = &[];
        assert_eq!(
            rs.join(&mut out, &lost, block_len),
            Err(Error::ReconstructRequired)
        );
        let short: Vec<&[u8]> = views.iter().map(|shard| &shard[..1]).collect();
        assert_eq!(rs.join(&mut out, &short, block_len), Err(Error::ShortData));
        let mut tiny = vec![0u8; block_len - 1];
        assert_eq!(
            rs.join(&mut tiny, &views, block_len),
            Err(Error::BufferTooSmall)
        );
    }
}

/// A list that does not fit the shape is an error.
#[test]
fn calls_report_a_shard_list_that_does_not_fit() {
    let rs = ReedSolomon::new(4, 2).expect("the shape builds");

    let mut too_few: Vec<Vec<u8>> = (0..5).map(|_| vec![0u8; 64]).collect();
    assert_eq!(
        rs.encode(&mut views(&mut too_few)),
        Err(Error::TooFewShards),
        "five shards for a 4x2 shape"
    );

    let mut uneven = vec![
        vec![0u8; 64],
        vec![0u8; 64],
        vec![0u8; 64],
        vec![0u8; 65],
        vec![0u8; 64],
        vec![0u8; 64],
    ];
    assert_eq!(
        rs.encode(&mut views(&mut uneven)),
        Err(Error::ShardSizeMismatch),
        "one shard of another length"
    );

    let mut empty: Vec<Vec<u8>> = (0..6).map(|_| Vec::new()).collect();
    assert_eq!(
        rs.encode(&mut views(&mut empty)),
        Err(Error::NoShardData),
        "no shard holds a byte"
    );
    assert_eq!(
        rs.verify(&refs(&empty)),
        Err(Error::NoShardData),
        "a verify of nothing"
    );

    // With every shard missing, there is nothing to rebuild from.
    let mut missing: Vec<Option<Vec<u8>>> = (0..6).map(|_| None).collect();
    assert_eq!(rs.reconstruct(&mut missing), Err(Error::NoShardData));
    assert_eq!(rs.reconstruct_data(&mut missing), Err(Error::NoShardData));

    // The wrong length is reported before the wrong count, as in the Go package.
    let mut uneven_missing: Vec<Option<Vec<u8>>> = (0..6).map(|_| Some(vec![7u8; 32])).collect();
    uneven_missing[1] = None;
    uneven_missing[2] = None;
    uneven_missing[3] = Some(vec![7u8; 33]);
    assert_eq!(
        rs.reconstruct(&mut uneven_missing),
        Err(Error::ShardSizeMismatch),
        "a reconstruct where a shard has another length"
    );

    // The shape needs four shards. Three are too few.
    let mut shards: Vec<Option<Vec<u8>>> = (0..6).map(|_| Some(vec![7u8; 32])).collect();
    shards[0] = None;
    shards[1] = None;
    shards[2] = Some(Vec::with_capacity(32));
    let before = shards.clone();
    assert_eq!(rs.reconstruct(&mut shards), Err(Error::TooFewShards));
    assert_eq!(shards, before, "a rebuild that fails leaves the list alone");

    // A shard with enough capacity is rebuilt in place.
    let mut roomy: Vec<Option<Vec<u8>>> = (0..6).map(|_| Some(vec![7u8; 32])).collect();
    let original = roomy.clone();
    roomy[4] = Some(Vec::with_capacity(64));
    roomy[5] = Some(Vec::new());
    rs.reconstruct(&mut roomy).expect("reconstruct");
    for index in 0..4 {
        assert_eq!(roomy[index], original[index], "a present shard changed");
    }
    assert_eq!(roomy[4].as_ref().expect("rebuilt").len(), 32);
    assert_eq!(roomy[5].as_ref().expect("rebuilt").len(), 32);
    assert!(
        roomy[4].as_ref().expect("rebuilt").capacity() >= 64,
        "the rebuild did not use the capacity the caller offered"
    );

    let rs = ReedSolomon::new(4, 2).expect("the shape builds");
    let mut tight = vec![0u8; 4 * 32 + 1];
    assert_eq!(
        rs.split(&mut tight, 4 * 32 + 1).err(),
        Some(Error::BufferTooSmall)
    );
    let mut enough = vec![0u8; rs.split_buffer_len(4 * 32 + 1)];
    assert!(rs.split(&mut enough, 4 * 32 + 1).is_ok());
    let mut no_block = vec![0u8; 256];
    assert_eq!(rs.split(&mut no_block, 0).err(), Some(Error::ShortData));
}

/// Shapes that the field cannot hold are errors.
#[test]
fn new_refuses_the_shapes_the_field_cannot_hold() {
    assert_eq!(ReedSolomon::new(0, 1).err(), Some(Error::InvalidShardCount));
    assert_eq!(
        ReedSolomon::with_options(0, 3, &Options::new().matrix(MatrixKind::Cauchy)).err(),
        Some(Error::InvalidShardCount)
    );
    assert_eq!(ReedSolomon::new(65536, 1).err(), Some(Error::TooManyShards));
    assert_eq!(
        ReedSolomon::new(257, 0).err(),
        Some(Error::InvalidShardCount)
    );
    assert_eq!(
        ReedSolomon::with_kernel(200, 57, &Options::new(), Box::new(reedsolomon::TableKernel))
            .err(),
        Some(Error::TooManyShards)
    );
    // These sums do not fit a `usize`.
    for (data, parity) in [(1, usize::MAX), (4, usize::MAX - 3), (usize::MAX, 1)] {
        assert_eq!(
            ReedSolomon::new(data, parity).err(),
            Some(Error::TooManyShards)
        );
        assert_eq!(
            ReedSolomon::with_options(data, parity, &Options::new().matrix(MatrixKind::Cauchy))
                .err(),
            Some(Error::TooManyShards)
        );
    }
    let rs = ReedSolomon::new(200, 56).expect("256 shards fill the field");
    assert_eq!(rs.total_shards(), 256);
    assert_eq!(rs.data_shards(), 200);
    assert_eq!(rs.parity_shards(), 56);
    // A shape without parity has nothing to encode, but its lists are still checked.
    let rs = ReedSolomon::new(3, 0).expect("no parity shard is a shape");
    let mut arrays = [[0u8; 16]; 3];
    let mut shards: Vec<&mut [u8]> = arrays.iter_mut().map(|a| &mut a[..]).collect();
    assert!(rs.encode(&mut shards).is_ok());
    let views: Vec<&[u8]> = shards.iter().map(|shard| &shard[..]).collect();
    assert!(
        rs.verify(&views)
            .expect("a block with no parity is always intact"),
        "a shape without a parity shard refused its own block"
    );
}
