//! The calls of the codec that no record of the Go package covers: the layout of `split`, `join`, and the errors of
//! a list or a shape that does not fit.

mod common;

use common::{Rand, refs, views};
use reedsolomon::{CodecKind, Error, MatrixKind, Options, ReedSolomon};

/// The page size that decides whether the shards of a block collide in the cache, and the distance
/// padding then puts between two shards. These are the constants of `Split` in the Go package.
const PAGE: usize = 4096;
const SHARD_PAD: usize = PAGE + 64;

/// The smallest shard size that gets that padding.
const MIN_PADDED: usize = 16 * 1024;

/// `verify` refuses a block with one byte flipped in any shard, on every codec.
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

/// `split` starts every parity shard on a cache line where the shard size is large and the buffer has the
/// room, wherever the buffer starts. The shard sizes are one that the line does not divide, a multiple of the
/// page, and a multiple of the line alone.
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
        // A buffer that holds only the shards keeps them back to back.
        let per_shard = block_len.div_ceil(data);
        assert_split_layout(&rs, block_len, (data + parity) * per_shard, 0);
    }
}

/// With `spaced_shards`, `split` moves every shard and keeps the bytes of the block.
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

/// `split` keeps the shards back to back in three cases.
///
/// - The shape has no parity shard to move.
/// - The shard size is not a multiple of the page size.
/// - The buffer has no room for the padding.
#[test]
fn split_keeps_the_shards_back_to_back_without_padding() {
    // The shards of this block are 16 KiB long, a size that gets padding where the shape has parity
    // shards. The block is three bytes short of the four shards. The last data shard therefore has
    // a tail that `split` zeroes.
    let per_shard = MIN_PADDED;
    let block_len = 4 * per_shard - 3;

    // A shape without a parity shard has nothing to move, even in a buffer with room to spare.
    let rs = ReedSolomon::new(4, 0).expect("the shape builds");
    assert_eq!(rs.split_buffer_len(block_len), 4 * per_shard);
    for buf_len in [4 * per_shard, 4 * per_shard + 3 * SHARD_PAD] {
        assert_split_layout(&rs, block_len, buf_len, 0);
    }

    // The same block with parity shards is padded in a buffer of the reported length, which has room for the way
    // to the next cache line. A buffer that holds only the shards keeps them back to back.
    let rs = ReedSolomon::new(4, 2).expect("the shape builds");
    let padded = rs.split_buffer_len(block_len);
    assert_eq!(padded, 6 * per_shard + 2 * SHARD_PAD + 63);
    assert_split_layout(&rs, block_len, padded, SHARD_PAD);
    assert_split_layout(&rs, block_len, 6 * per_shard, 0);

    // A shard size that is not a multiple of the page size gets no padding, whatever the room.
    let block_len = 4 * 1000 - 3;
    assert_eq!(rs.split_buffer_len(block_len), 6 * 1000);
    assert_split_layout(&rs, block_len, 6 * 1000 + 2 * SHARD_PAD, 0);
}

/// Splits a block of `block_len` bytes inside a buffer of `buf_len` bytes, and checks where the
/// shards are. The data shards follow each other. The first parity shard starts on the first cache line
/// `gap` bytes after the last data shard, and the parity shards are `gap` bytes apart. With a `gap` of 0
/// every shard follows the one before it. The tail of the last data
/// shard and every parity shard come back zeroed. No byte outside the shards changes.
fn assert_split_layout(rs: &ReedSolomon, block_len: usize, buf_len: usize, gap: usize) {
    let (data, parity) = (rs.data_shards(), rs.parity_shards());
    let name = format!("{data}x{parity} block {block_len} buffer {buf_len}");
    let mut rng = Rand {
        state: 0xB10C ^ (data * 256 + parity) as u64,
    };
    let payload = rng.bytes(block_len);

    // The bytes past the block are not zero, so that the check of the zeroed bytes means something.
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
        // Mark every shard with its own byte, so that the buffer shows where each one really is.
        for (index, shard) in shards.iter_mut().enumerate() {
            shard.fill(0x10 + index as u8);
        }
    }

    // Every byte of a shard holds the mark of that shard. Every other byte keeps the value it had
    // before the split.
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

/// `join` puts the data shards back in order, and errors name what is missing.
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

        // The call may ask for fewer bytes than the block holds, and stops inside a shard.
        let mut head = vec![0u8; block_len / 2];
        let written = rs
            .join(&mut head, &views, block_len / 2)
            .expect("short join");
        assert_eq!(written, block_len / 2);
        assert_eq!(head, payload[..block_len / 2]);

        // Fewer shards than the shape has data shards is too few.
        assert_eq!(
            rs.join(&mut out, &views[..data - 1], block_len),
            Err(Error::TooFewShards)
        );
        // A shard the reader lost holds no bytes, which is what `reconstruct_data` is for.
        let mut lost = views.clone();
        lost[0] = &[];
        assert_eq!(
            rs.join(&mut out, &lost, block_len),
            Err(Error::ReconstructRequired)
        );
        // Shards that are too short together cannot hold the block.
        let short: Vec<&[u8]> = views.iter().map(|shard| &shard[..1]).collect();
        assert_eq!(rs.join(&mut out, &short, block_len), Err(Error::ShortData));
        // The destination has to hold the bytes the call asks for.
        let mut tiny = vec![0u8; block_len - 1];
        assert_eq!(
            rs.join(&mut tiny, &views, block_len),
            Err(Error::BufferTooSmall)
        );
    }
}

/// The checks of a call refuse a shard list that does not fit the shape.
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

    // A reconstruct of nothing has no data to work from, as in the Go package.
    let mut missing: Vec<Option<Vec<u8>>> = (0..6).map(|_| None).collect();
    assert_eq!(rs.reconstruct(&mut missing), Err(Error::NoShardData));
    assert_eq!(rs.reconstruct_data(&mut missing), Err(Error::NoShardData));

    // A shard of another length is the size error, even where the count would not be enough.
    let mut uneven_missing: Vec<Option<Vec<u8>>> = (0..6).map(|_| Some(vec![7u8; 32])).collect();
    uneven_missing[1] = None;
    uneven_missing[2] = None;
    uneven_missing[3] = Some(vec![7u8; 33]);
    assert_eq!(
        rs.reconstruct(&mut uneven_missing),
        Err(Error::ShardSizeMismatch),
        "a reconstruct where a shard has another length"
    );

    // Four of six shards are enough for a 4x2 shape, three are not.
    let mut shards: Vec<Option<Vec<u8>>> = (0..6).map(|_| Some(vec![7u8; 32])).collect();
    shards[0] = None;
    shards[1] = None;
    shards[2] = Some(Vec::with_capacity(32));
    let before = shards.clone();
    assert_eq!(rs.reconstruct(&mut shards), Err(Error::TooFewShards));
    assert_eq!(shards, before, "a rebuild that fails leaves the list alone");

    // A missing shard that still has the capacity for the block is filled in that capacity.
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

    // A buffer without room for the parity is too small, and the reported length is enough.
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

/// The constructors refuse the shapes the field cannot hold.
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
    // The sum of these two counts leaves the range of a usize.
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
    // A shape with no parity shard encodes nothing and verifies a block of its own size.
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
