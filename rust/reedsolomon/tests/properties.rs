//! Property tests of the codec: what must hold for every shape, size and lost shard set, whatever
//! the bytes are. The vectors of `vectors.rs` pin the exact bytes; these tests cover the round trips
//! and the errors that go with them.

mod common;

use common::{refs, views};
use reedsolomon::Error;
use reedsolomon::ReedSolomon;
use reedsolomon::{MatrixKind, Options};

/// The page size that decides whether the shards of a block collide in the cache, and the distance
/// padding then puts between two shards. These are the constants of `Split` in the Go package.
const PAGE: usize = 4096;
const SHARD_PAD: usize = PAGE + 64;

/// The smallest shard size that gets that padding.
const MIN_PADDED: usize = 16 * 1024;

/// The shapes the property tests run over.
const SHAPES: [(usize, usize); 12] = [
    (1, 1),
    (1, 4),
    (2, 1),
    (3, 2),
    (4, 4),
    (5, 3),
    (6, 2),
    (7, 6),
    (8, 4),
    (10, 3),
    (12, 10),
    (17, 3),
];

/// The shard sizes the property tests run over.
const SIZES: [usize; 4] = [1, 63, 64, 4096];

/// Xorshift64star, which fills the blocks of these tests with bytes that never change. The generator
/// of `vectors.rs` has to agree with the Go package, and this one only has to be reproducible.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        for b in &mut out {
            *b = self.next_u64() as u8;
        }
        out
    }
}

/// Builds the shard list of a block: the data shards filled by `rng`, the parity shards empty and
/// ready for `encode`.
fn block(data: usize, parity: usize, size: usize, rng: &mut Rng) -> Vec<Vec<u8>> {
    let mut shards: Vec<Vec<u8>> = (0..data).map(|_| rng.bytes(size)).collect();
    shards.extend((0..parity).map(|_| vec![0u8; size]));
    shards
}

/// The shard list `reconstruct` takes, where a shard the caller lost is the empty `Vec` that still
/// has the capacity to hold the block.
fn option_shards(shards: Vec<Vec<u8>>, size: usize) -> Vec<Option<Vec<u8>>> {
    shards
        .into_iter()
        .map(|shard| {
            if shard.is_empty() {
                Some(Vec::with_capacity(size))
            } else {
                Some(shard)
            }
        })
        .collect()
}

/// Rebuilds a block that lost shards. One shard of the block goes missing at a time, then a random
/// set of `parity` shards, and finally `parity + 1` shards, which no shape can recover. Every shard
/// that comes back has to hold the bytes the block started with.
#[test]
fn encode_then_lose_shards_then_reconstruct_gives_the_original() {
    for (data, parity) in SHAPES {
        for &size in &SIZES {
            for kind in [MatrixKind::Vandermonde, MatrixKind::Cauchy] {
                let rs = ReedSolomon::with_options(data, parity, &Options::new().matrix(kind))
                    .expect("the shape builds");
                let mut rng =
                    Rng(0x9E37_79B9_7F4A_7C15 ^ ((size * 131 + data * 17 + parity) as u64));
                let mut original = block(data, parity, size, &mut rng);
                rs.encode(&mut views(&mut original))
                    .expect("the block encodes");
                let total = data + parity;

                // One lost shard at a time, which covers a data shard and a parity shard of every
                // shape, and needs nothing but the shards the block still has.
                for lost_index in 0..total {
                    let mut missing = option_shards(omit(&original, &[lost_index]), size);
                    rs.reconstruct(&mut missing).unwrap_or_else(|err| {
                        panic!("{data}x{parity} {kind:?} size {size} lost {lost_index}: {err}")
                    });
                    assert_shards_back(
                        &missing,
                        &original,
                        data,
                        parity,
                        size,
                        kind,
                        &[lost_index],
                    );
                }

                // A random set of the most shards the shape can lose, and one more than that.
                let lost = lost_set(data, parity, &mut rng, parity);
                let mut missing = option_shards(omit(&original, &lost), size);
                rs.reconstruct(&mut missing).unwrap_or_else(|err| {
                    panic!("{data}x{parity} {kind:?} size {size} lost {lost:?}: {err}")
                });
                assert_shards_back(&missing, &original, data, parity, size, kind, &lost);
                let views: Vec<&[u8]> = missing
                    .iter()
                    .map(|shard| {
                        shard
                            .as_ref()
                            .expect("the block came back complete")
                            .as_slice()
                    })
                    .collect();
                assert!(
                    rs.verify(&views).expect("verify"),
                    "{data}x{parity} {kind:?} size {size} lost {lost:?} did not verify after reconstruction"
                );

                let too_many = lost_set(data, parity, &mut rng, parity + 1);
                let mut missing = option_shards(omit(&original, &too_many), size);
                // A shape of one data shard has no shard left then.
                let want = if data == 1 {
                    Error::NoShardData
                } else {
                    Error::TooFewShards
                };
                assert_eq!(
                    rs.reconstruct(&mut missing),
                    Err(want),
                    "{data}x{parity} {kind:?} size {size} recovered {too_many:?}, which is more shards than the shape can lose"
                );
            }
        }
    }
}

/// The shard list of a block with the shards of `lost` emptied.
fn omit(shards: &[Vec<u8>], lost: &[usize]) -> Vec<Vec<u8>> {
    shards
        .iter()
        .cloned()
        .enumerate()
        .map(|(index, shard)| {
            if lost.contains(&index) {
                Vec::new()
            } else {
                shard
            }
        })
        .collect()
}

/// `count` different shard indices of a block of `data + parity` shards, drawn by `rng`.
fn lost_set(data: usize, parity: usize, rng: &mut Rng, count: usize) -> Vec<usize> {
    let total = data + parity;
    let count = count.min(total);
    let mut lost = Vec::with_capacity(count);
    while lost.len() < count {
        let candidate = (rng.next_u64() % total as u64) as usize;
        if !lost.contains(&candidate) {
            lost.push(candidate);
        }
    }
    lost
}

/// Every shard of a reconstruction has to be there and to hold the bytes the block started with.
fn assert_shards_back(
    missing: &[Option<Vec<u8>>],
    original: &[Vec<u8>],
    data: usize,
    parity: usize,
    size: usize,
    kind: MatrixKind,
    lost: &[usize],
) {
    for (index, shard) in missing.iter().enumerate() {
        let rebuilt = shard.as_ref().unwrap_or_else(|| {
            panic!(
                "{data}x{parity} {kind:?} size {size} lost {lost:?}: shard {index} stayed missing"
            )
        });
        assert_eq!(
            rebuilt.len(),
            size,
            "{data}x{parity} {kind:?} size {size} lost {lost:?}: shard {index} has the wrong length"
        );
        assert_eq!(
            rebuilt, &original[index],
            "{data}x{parity} {kind:?} size {size} lost {lost:?}: shard {index} is not what the block held"
        );
    }
}

/// Encodes a block, loses exactly `parity` shards, and requires the data shards back. Losing that
/// many shards is the most a shape can take.
#[test]
fn encode_then_lose_parity_shards_then_reconstruct_gives_the_original() {
    for (data, parity) in SHAPES {
        for &size in &SIZES {
            let rs = ReedSolomon::new(data, parity).expect("the shape builds");
            let mut rng = Rng(0x2545_F491_4F6C_DD1D ^ ((size * 31 + data * 7 + parity) as u64));
            let original = block(data, parity, size, &mut rng);
            let mut shards = original.clone();
            rs.encode(&mut views(&mut shards)).expect("encode");

            let mut missing: Vec<Option<Vec<u8>>> = shards.into_iter().map(Some).collect();
            for slot in &mut missing[data..data + parity] {
                *slot = None;
            }
            rs.reconstruct(&mut missing).expect("reconstruct");
            for index in 0..data {
                assert_eq!(
                    missing[index].as_ref().expect("rebuilt"),
                    &original[index],
                    "{data}x{parity} size {size} changed data shard {index}"
                );
            }
            for (offset, slot) in missing[data..].iter().enumerate() {
                let index = data + offset;
                assert!(
                    matches!(slot, Some(shard) if shard.len() == size),
                    "{data}x{parity} size {size} did not rebuild parity shard {index}"
                );
            }
        }
    }
}

/// `verify` accepts an encoded block and refuses it after a single flipped byte, in a data shard and
/// in a parity shard.
#[test]
fn verify_is_false_after_a_flipped_byte() {
    for (data, parity) in SHAPES {
        for &size in &SIZES {
            let rs = ReedSolomon::new(data, parity).expect("the shape builds");
            let mut rng = Rng(0x1234_5678_9ABC_DEF0 ^ ((size * 7 + data + parity * 13) as u64));
            let mut shards = block(data, parity, size, &mut rng);
            rs.encode(&mut views(&mut shards)).expect("encode");
            assert!(
                rs.verify(&refs(&shards)).expect("verify"),
                "{data}x{parity} size {size} refused its own block"
            );

            for index in 0..data + parity {
                shards[index][size - 1] ^= 1;
                assert!(
                    !rs.verify(&refs(&shards)).expect("verify"),
                    "{data}x{parity} size {size} accepted a block with byte {size} of shard {index} flipped"
                );
                shards[index][size - 1] ^= 1;
                assert!(
                    rs.verify(&refs(&shards)).expect("verify"),
                    "{data}x{parity} size {size} refused the block after the byte was put back"
                );
            }
        }
    }
}

/// `reconstruct_data` brings the data shards back and leaves the missing parity shards empty.
#[test]
fn reconstruct_data_fills_the_data_shards_only() {
    for (data, parity) in SHAPES {
        let rs = ReedSolomon::new(data, parity).expect("the shape builds");
        let size = 512;
        let mut rng = Rng(0xFACE_B00C ^ (data * 256 + parity) as u64);
        let original = block(data, parity, size, &mut rng);
        let mut shards = original.clone();
        rs.encode(&mut views(&mut shards)).expect("encode");

        // One data shard and one parity shard, which any shape of this list can recover. A shape
        // with one parity shard only loses that shard.
        let mut lost = vec![data];
        if parity > 1 {
            lost.push(0);
        }
        let mut missing: Vec<Option<Vec<u8>>> = shards.into_iter().map(Some).collect();
        for &index in &lost {
            missing[index] = None;
        }
        rs.reconstruct_data(&mut missing)
            .unwrap_or_else(|err| panic!("{data}x{parity} lost {lost:?} reconstruct_data: {err}"));
        for index in 0..data {
            assert_eq!(
                missing[index]
                    .as_ref()
                    .expect("a data shard is always rebuilt"),
                &original[index],
                "{data}x{parity} did not rebuild data shard {index}"
            );
        }
        for &index in &lost {
            if index < data {
                continue;
            }
            assert!(
                missing[index].is_none(),
                "{data}x{parity} rebuilt the missing parity shard {index}, which reconstruct_data leaves empty"
            );
        }
    }
}

/// The layout of `split` is the layout of the Go `Split` in a buffer that starts on a cache line. `split` puts the
/// data shards one after the other. `split` moves the parity shards apart by one page plus one cache line. The
/// function does this where the shard size is a multiple of the page size and the buffer has the room.
#[test]
fn split_lays_the_shards_like_the_go_package() {
    for (data, parity, block_len) in [(8, 4, 1usize << 20), (5, 3, 10_000)] {
        let rs = ReedSolomon::new(data, parity).expect("the shape builds");
        let per_shard = block_len.div_ceil(data);
        let gap = if per_shard >= MIN_PADDED && per_shard % PAGE == 0 {
            SHARD_PAD
        } else {
            0
        };
        assert_split_layout(&rs, block_len, rs.split_buffer_len(block_len), gap);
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
    let payload = Rng(7).bytes(block_len);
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
    let mut rng = Rng(0xB10C ^ (data * 256 + parity) as u64);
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

/// The bytes a block is short of a full last data shard are zeroed, every parity shard starts empty,
/// and `encode` leaves the data shards alone.
#[test]
fn split_zeroes_the_tail_and_encode_keeps_the_data_shards() {
    for (data, parity) in SHAPES {
        let block_len = data * 300 + 1;
        let rs = ReedSolomon::new(data, parity).expect("the shape builds");
        let mut rng = Rng(0x0DD1 ^ (data * 256 + parity) as u64);
        let payload = rng.bytes(block_len);

        let mut buf = vec![0xA5; rs.split_buffer_len(block_len)];
        buf[..block_len].copy_from_slice(&payload);
        let per_shard = block_len.div_ceil(data);
        let mut shards = rs.split(&mut buf, block_len).expect("split");
        assert_eq!(shards.len(), data + parity);
        let data_shards: Vec<Vec<u8>> = shards[..data].iter().map(|shard| shard.to_vec()).collect();
        assert!(
            shards[data..]
                .iter()
                .all(|shard| shard.iter().all(|&b| b == 0)),
            "{data}x{parity} handed out a parity shard that is not zeroed"
        );

        rs.encode(&mut shards).expect("encode");
        let written: Vec<Vec<u8>> = shards.iter().map(|shard| shard.to_vec()).collect();
        drop(shards);
        for index in 0..data {
            assert_eq!(
                written[index], data_shards[index],
                "{data}x{parity} changed data shard {index} while encoding"
            );
        }
        // The views are the buffer, in the order of the layout.
        for index in 0..data {
            assert_eq!(
                written[index][..],
                buf[index * per_shard..index * per_shard + per_shard],
                "{data}x{parity} data shard {index} is not the buffer at its offset"
            );
        }
        assert!(
            buf[block_len..data * per_shard].iter().all(|&b| b == 0),
            "{data}x{parity} did not zero the bytes its last data shard is short of the block"
        );
    }
}

/// `join` puts the data shards back in order, and errors name what is missing.
#[test]
fn join_returns_the_block_and_reports_short_input() {
    for (data, parity) in SHAPES {
        let block_len = data * 129 + 7;
        let rs = ReedSolomon::new(data, parity).expect("the shape builds");
        let mut rng = Rng(0x1010 ^ (data * 256 + parity) as u64);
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
    // The kernel of the codec is the one `new` starts with. On a Linux system for arm64 and on a
    // Linux or Windows system for amd64, `new` starts with the generated kernel of the platform. On
    // every other target, `new` starts with the portable kernel. On amd64 the name is the name of
    // the dispatch table the CPU qualifies for. The portable kernel stands in when no table
    // qualifies.
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    assert_ne!(
        rs.kernel_name(),
        "table",
        "the portable kernel is not the one new chooses"
    );
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    ))]
    {
        use reedsolomon::x86::Table;
        if Table::ALL.iter().any(|table| table.ready()) {
            assert_ne!(
                rs.kernel_name(),
                "table",
                "the portable kernel is not the one new chooses"
            );
        } else {
            assert_eq!(
                rs.kernel_name(),
                "table",
                "no table holds the instructions of this CPU"
            );
        }
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_os = "linux"),
        all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows")
        )
    )))]
    assert_eq!(rs.kernel_name(), "table");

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

    // The two matrices of a shape differ, which is what the option of the Go package does.
    let default = ReedSolomon::new(5, 3).expect("the shape builds");
    let cauchy = ReedSolomon::with_options(5, 3, &Options::new().matrix(MatrixKind::Cauchy))
        .expect("the shape builds");
    assert_ne!(
        default.matrix_row(5),
        cauchy.matrix_row(5),
        "the Cauchy matrix is the default matrix"
    );
    for index in 0..5 {
        assert_eq!(
            default.matrix_row(index).unwrap()[index],
            1,
            "the data row {index}"
        );
        assert_eq!(
            cauchy.matrix_row(index).unwrap()[index],
            1,
            "the Cauchy data row {index}"
        );
    }
}

/// A shape of one data shard and no parity shard is the smallest shape the codec builds. `split`
/// hands back the block as one shard, `encode` has no parity shard to fill, `verify` accepts it, and
/// `join` gives the block back byte for byte.
#[test]
fn one_data_shard_and_no_parity_shard_round_trips_a_block() {
    let rs = ReedSolomon::new(1, 0).expect("one data shard is a shape");
    for &block_len in &[1usize, 7, 63, 4095, 4096, 8192, 65_536, 1 << 20] {
        // The one shard of the block is the block, so the layout needs no room past it.
        assert_eq!(
            rs.split_buffer_len(block_len),
            block_len,
            "block {block_len} of a 1x0 shape asks for another buffer length"
        );
        let mut rng = Rng(0x1DA5_B00C ^ (block_len as u64));
        let payload = rng.bytes(block_len);

        let mut buf = vec![0u8; rs.split_buffer_len(block_len)];
        buf[..block_len].copy_from_slice(&payload);
        let mut shards = rs
            .split(&mut buf, block_len)
            .unwrap_or_else(|err| panic!("split of block {block_len}: {err}"));
        assert_eq!(shards.len(), 1, "block {block_len} of a 1x0 shape");
        assert_eq!(shards[0].len(), block_len, "block {block_len} shard length");
        assert_eq!(shards[0], &payload[..], "block {block_len} data shard");

        rs.encode(&mut shards)
            .unwrap_or_else(|err| panic!("encode of block {block_len}: {err}"));
        let views: Vec<&[u8]> = shards.iter().map(|shard| &shard[..]).collect();
        assert!(
            rs.verify(&views).expect("verify"),
            "block {block_len} of a 1x0 shape refused its own parity"
        );

        let mut out = vec![0u8; block_len];
        assert_eq!(
            rs.join(&mut out, &views, block_len),
            Ok(block_len),
            "join of block {block_len}"
        );
        assert_eq!(out, payload, "block {block_len} did not join back");
    }
}
