//! Tests the Leopard codecs through [`ReedSolomon`], and compares them with the record `leopard_api.bin`.

#[path = "../../tests/common/mod.rs"]
pub(crate) mod common;
mod gf16;
mod gf8;

use super::field::{self, Element};
use super::{Leopard, MIN_CHUNK, UNIT, WORKING_SET};
use crate::{CodecKind, Error, Options, ReedSolomon, gf65536};
use common::records::{self, Cursor, Expected};
use common::{Rand, refs, views, without};

const KINDS: [CodecKind; 2] = [CodecKind::Leopard, CodecKind::Leopard16];

fn codec(kind: CodecKind, data: usize, parity: usize) -> ReedSolomon {
    match ReedSolomon::with_options(data, parity, &Options::new().codec(kind)) {
        Ok(codec) => codec,
        Err(error) => panic!("{data}x{parity}: {error}"),
    }
}

/// The data shards with their parity.
fn block_of(codec: &ReedSolomon, mut data: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    // The parity shards start with other bytes, because an encode must not read them.
    let size = data[0].len();
    data.resize(codec.total_shards(), vec![0x5a; size]);
    codec.encode(&mut views(&mut data)).unwrap();
    data
}

type Shards = Vec<Option<Vec<u8>>>;

fn rebuild(codec: &ReedSolomon, shards: &mut Shards, data_only: bool) -> Result<(), Error> {
    match data_only {
        true => codec.reconstruct_data(shards),
        false => codec.reconstruct(shards),
    }
}

/// Loses the shards `lost` and rebuilds them.
fn restore(
    codec: &ReedSolomon,
    block: &[Vec<u8>],
    lost: &[usize],
    data_only: bool,
) -> Result<Shards, Error> {
    let mut shards = without(block, lost);
    rebuild(codec, &mut shards, data_only)?;
    Ok(shards)
}

/// The text of the Go package for an error.
fn go_message<T>(result: &Result<T, Error>) -> &'static str {
    match result {
        Ok(_) => "",
        Err(Error::InvalidShardCount) => {
            "cannot create Encoder with less than one data shard or less than zero parity shards"
        }
        Err(Error::TooManyShards) => "cannot create Encoder with more than 256 data+parity shards",
        Err(Error::UnsupportedShape) => {
            "data and parity shard combination not supported by leopard encoder"
        }
        Err(Error::TooFewShards) => "too few shards given",
        Err(error) => panic!("a Leopard codec does not answer {error:?}"),
    }
}

/// Random shapes, bytes and losses.
struct Draw(Rand);

impl Draw {
    fn new(seed: u64) -> Self {
        Self(Rand { state: seed })
    }

    fn below(&mut self, end: usize) -> usize {
        (self.0.next_u64() % end as u64) as usize
    }

    fn shards(&mut self, count: usize, size: usize) -> Vec<Vec<u8>> {
        self.0.shards(count, size)
    }

    fn losses(&mut self, total: usize, count: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..total).collect();
        for i in 0..count {
            let other = i + self.below(total - i);
            order.swap(i, other);
        }
        order.truncate(count);
        order
    }
}

/// Checks that a rebuild gives `lost` back, and that a rebuild of the data leaves lost parity shards missing.
fn assert_round_trip(codec: &ReedSolomon, size: usize, lost: &[usize], draw: &mut Draw) {
    let data = codec.data_shards();
    let block = block_of(codec, draw.shards(data, size));
    let context = || format!("{codec:?}, size {size}, lost {lost:?}");
    assert_eq!(codec.verify(&refs(&block)), Ok(true), "{}", context());
    let rebuilt = restore(codec, &block, lost, false).unwrap();
    assert!(rebuilt == without(&block, &[]), "{}", context());
    let lost_parity: Vec<usize> = lost.iter().copied().filter(|&i| i >= data).collect();
    let rebuilt = restore(codec, &block, lost, true).unwrap();
    assert!(rebuilt == without(&block, &lost_parity), "{}", context());
}

/// One codec serves all lengths of a shape, so that short calls get the scratch memory of long ones.
#[test]
fn random_shapes_round_trip() {
    let mut draw = Draw::new(1);
    for kind in KINDS {
        for (max_data, max_parity) in [(128, 32), (8, 64)] {
            for _ in 0..40 {
                let shape = (1 + draw.below(max_data), 1 + draw.below(max_parity));
                let codec = codec(kind, shape.0, shape.1);
                for units in [1 + draw.below(20), 1, 1 + draw.below(3)] {
                    let count = 1 + draw.below(shape.1);
                    let lost = draw.losses(shape.0 + shape.1, count);
                    assert_round_trip(&codec, units * UNIT, &lost, &mut draw);
                }
            }
        }
    }
}

/// Shapes where the size of a transform changes, and the widest ones of GF(2^8). Each loses as much as it can.
#[test]
fn edge_shapes_survive_as_many_losses_as_parity_shards() {
    let mut draw = Draw::new(5);
    let shapes = [
        (1, 1),
        (1, 2),
        (1, 128),
        (2, 1),
        (3, 5),
        (4, 4),
        (5, 4),
        (4, 5),
        (17, 33),
        (255, 1),
        (128, 128),
        (192, 64),
    ];
    for (data, parity) in shapes {
        let lost = draw.losses(data + parity, parity);
        for kind in KINDS {
            assert_round_trip(&codec(kind, data, parity), 128, &lost, &mut draw);
        }
    }
}

/// Shapes that only GF(2^16) can code, with lengths up to more than one chunk.
#[test]
fn wide_shapes_round_trip() {
    let mut draw = Draw::new(6);
    for ((data, parity), sizes) in [
        ((250, 8), &[(64 << 10) + 64, 64, 4096, 128][..]),
        ((200, 300), &[4096, 64, 128]),
        ((1000, 200), &[128, 64]),
        ((3000, 1000), &[64]),
    ] {
        let codec = codec(CodecKind::Auto, data, parity);
        for &size in sizes {
            let lost = draw.losses(data + parity, parity);
            assert_round_trip(&codec, size, &lost, &mut draw);
        }
    }
}

/// Each unit is coded on its own, so cutting a shard into parts must not change its bytes.
#[test]
fn long_shards_code_like_their_parts() {
    let mut draw = Draw::new(7);
    for (kind, chunk) in KINDS.into_iter().zip([u8::MAX_CHUNK, u16::MAX_CHUNK]) {
        let codec = codec(kind, 5, 3);
        let long = block_of(&codec, draw.shards(5, 2 * chunk + 3 * UNIT));
        let part = |shard: &Vec<u8>| shard[..2 * chunk + 2 * UNIT].to_vec();
        let short = block_of(&codec, long[..5].iter().map(part).collect());
        assert!(short.iter().eq(&long.iter().map(part).collect::<Vec<_>>()));
        let rebuilt = restore(&codec, &long, &[0, 4, 6], false).unwrap();
        assert!(rebuilt == without(&long, &[]));
    }
}

#[test]
fn threads_share_a_codec() {
    for kind in KINDS {
        let codec = codec(kind, 10, 4);
        std::thread::scope(|scope| {
            for seed in 0..4 {
                let codec = &codec;
                scope.spawn(move || {
                    let mut draw = Draw::new(seed);
                    for units in [9, 1, 4] {
                        let lost = draw.losses(14, 4);
                        assert_round_trip(codec, units * UNIT, &lost, &mut draw);
                    }
                });
            }
        });
    }
}

/// A locator depends on lost parity shards too, also when the call rebuilds only data. A cache that forgot them would
/// give wrong bytes.
#[test]
fn the_cache_tells_loss_patterns_apart() {
    let mut draw = Draw::new(12);
    for kind in KINDS {
        let options = Options::new().codec(kind);
        let cached = ReedSolomon::with_options(8, 4, &options).unwrap();
        let plain = ReedSolomon::with_options(8, 4, &options.inversion_cache(false)).unwrap();
        let block = block_of(&cached, draw.shards(8, 128));
        let patterns: [&[usize]; 5] = [&[0, 8], &[0, 8, 9], &[0], &[0, 1], &[0, 1, 8]];
        for (lost, data_only) in patterns
            .iter()
            .flat_map(|lost| [(lost, true), (lost, false)])
        {
            let kept: Vec<usize> = lost
                .iter()
                .copied()
                .filter(|&i| data_only && i >= 8)
                .collect();
            // The second rebuild of a loss reads the cache.
            for codec in [&cached, &cached, &plain] {
                let rebuilt = restore(codec, &block, lost, data_only).unwrap();
                assert!(rebuilt == without(&block, &kept), "lost {lost:?}");
            }
        }
    }
}

/// The key of the cache has room for 256 shards, so a wider shape has no cache.
#[test]
fn a_shape_past_256_shards_keeps_no_locators() {
    let locators = |data| {
        Leopard::<u16>::new(data, 56, &Options::new())
            .unwrap()
            .locators
    };
    assert!(locators(200).is_some());
    assert!(locators(201).is_none());
}

/// A sum that does not fit is an error and no panic.
#[test]
fn oversized_shapes_are_refused() {
    let options = Options::new();
    for (data, parity) in [(usize::MAX, 1), (1, usize::MAX), (usize::MAX, usize::MAX)] {
        let answer = Leopard::<u8>::new(data, parity, &options).map(|_| ());
        assert_eq!(answer, Err(Error::TooManyShards));
        let answer = Leopard::<u16>::new(data, parity, &options).map(|_| ());
        assert_eq!(answer, Err(Error::TooManyShards));
    }
}

/// A chunk is a multiple of a unit, and the buffers stay within the limit until the chunk has its least length.
#[test]
fn a_chunk_is_a_whole_count_of_units() {
    let codec = Leopard::<u16>::new(1, 1, &Options::new()).unwrap();
    for buffers in (1..=17).map(|bits| 1 << bits) {
        for size in (UNIT..u16::MAX_CHUNK + 3 * UNIT).step_by(UNIT) {
            let chunk = codec.chunk(size, buffers);
            assert!(chunk > 0 && chunk <= size && chunk.is_multiple_of(UNIT));
            assert!(chunk <= MIN_CHUNK || chunk * buffers <= WORKING_SET);
        }
    }
}

/// Compares a locator with the transforms over the whole field, which define it. The exponents 0 and the order name the
/// same factor.
fn assert_locator_matches_the_whole_field<E: Element>(size: usize) {
    let mut draw = Draw::new(11);
    let lost: Vec<bool> = (0..size).map(|_| draw.below(3) == 0).collect();
    let short = field::error_locator(lost.iter().copied(), &field::fold_walsh::<E>(size));
    let whole_pattern = (0..E::COUNT).map(|position| position < size && lost[position]);
    let whole = field::error_locator(whole_pattern, &E::tables().log_walsh);
    for (short, whole) in short.iter().zip(&whole) {
        assert_eq!(
            short.index() % E::ORDER.index(),
            whole.index() % E::ORDER.index()
        );
    }
}

#[test]
fn the_locator_matches_the_whole_field() {
    for size in [2, 32, 256] {
        assert_locator_matches_the_whole_field::<u8>(size);
        assert_locator_matches_the_whole_field::<u16>(size);
    }
}

/// The kinds of records that concern this crate.
const KIND_ENCODE: u8 = 2;
const KIND_RECONSTRUCT: u8 = 3;
const KIND_WORK: u8 = 4;
const KIND_MULTIPLY: u8 = 5;
const KIND_SLICE: u8 = 6;
const KIND_SLICE8: u8 = 7;

/// The cases of the record that concern a Leopard codec: the index, the two counts, the length of a shard and the
/// codec.
const BLOCK_CASES: [(usize, usize, usize, usize, CodecKind); 5] = [
    (4, 12, 4, 4096, CodecKind::Leopard16),
    (6, 300, 28, 4096, CodecKind::Leopard16),
    (7, 300, 28, 128, CodecKind::Leopard16),
    (8, 12, 4, 4096, CodecKind::Leopard),
    (10, 60, 20, 4096, CodecKind::Leopard),
];

/// The cases with an allocator that works: the index, the codec, and whether the call is a rebuild. All use 12x4 shards
/// of 4096 bytes.
const WORK_CASES: [(usize, CodecKind, bool); 4] = [
    (0, CodecKind::Leopard16, false),
    (1, CodecKind::Leopard16, true),
    (6, CodecKind::Leopard, false),
    (7, CodecKind::Leopard, true),
];

/// A field of a record.
enum Answer<'a> {
    Number(u64),
    Bytes(Expected<'a>),
}

impl Answer<'_> {
    fn number(&self) -> u64 {
        match self {
            Answer::Number(number) => *number,
            Answer::Bytes(_) => panic!("the field holds bytes"),
        }
    }

    fn matches(&self, got: &[u8]) -> bool {
        match self {
            Answer::Number(_) => panic!("the field holds a number"),
            Answer::Bytes(expected) => expected.matches(got),
        }
    }
}

/// Fills `bytes` as the Go test does, with one byte per random number.
fn api_fill(seed: u64, bytes: &mut [u8]) {
    let mut rand = Rand { state: seed };
    for byte in bytes {
        *byte = rand.next_u64().to_le_bytes()[3];
    }
}

/// The shards of a case after its call.
fn api_block(codec: &ReedSolomon, size: usize, is_rebuild: bool) -> Vec<Vec<u8>> {
    let (data, parity) = (codec.data_shards(), codec.parity_shards());
    let mut shards = vec![vec![0; size]; data];
    for (i, shard) in shards.iter_mut().enumerate() {
        let seed = data * 40503 + parity * 7919 + size * 131 + i * 31;
        api_fill(seed as u64 | 1, shard);
    }
    if !is_rebuild {
        return block_of(codec, shards);
    }
    // The Go test rebuilds a block whose parity it never computed, so those shards are zeros.
    shards.resize(data + parity, vec![0; size]);
    let lost = [1, data, data + parity - 1];
    let rebuilt = restore(codec, &shards, &lost, false).unwrap();
    rebuilt.into_iter().map(Option::unwrap).collect()
}

/// Compares the crate with the parts of `leopard_api.bin` that concern a Leopard codec or GF(2^16).
#[test]
fn api_records_match() {
    let Some(file) = records::read("leopard_api.bin") else {
        return;
    };
    let mut cursor = Cursor(&file);
    assert_eq!(cursor.take(8), b"LEOAPI01");
    let mut replayed = [0; 8];
    while !cursor.is_done() {
        let (kind, i, _) = (cursor.u8(), cursor.u32(), cursor.u32());
        let answers: Vec<Answer> = (0..cursor.u32())
            .map(|_| match cursor.u8() {
                1 => Answer::Number(cursor.u64()),
                2 => {
                    let length = cursor.u32();
                    Answer::Bytes(Expected::Bytes(cursor.take(length)))
                }
                3 => Answer::Bytes(Expected::Digest(cursor.take(32))),
                tag => panic!("unknown field tag {tag}"),
            })
            .collect();
        let number = |field: usize| answers[field].number() as usize;
        let is_refused = |message: usize| !answers[message].matches(b"");
        match kind {
            KIND_ENCODE | KIND_RECONSTRUCT | KIND_WORK => {
                let case = if kind == KIND_WORK {
                    let case = WORK_CASES.iter().find(|case| case.0 == i);
                    case.map(|&(_, field, rebuild)| (12, 4, 4096, field, rebuild))
                } else {
                    let case = BLOCK_CASES.iter().find(|case| case.0 == i);
                    case.map(|&(_, data, parity, size, field)| {
                        (data, parity, size, field, kind == KIND_RECONSTRUCT)
                    })
                };
                let Some((data, parity, size, kind_of_codec, is_rebuild)) = case else {
                    continue;
                };
                let codec = codec(kind_of_codec, data, parity);
                let block = api_block(&codec, size, is_rebuild);
                // In front of the shards are two errors, each a number and a text, and the count of shards.
                assert_eq!((number(0), number(2), number(4)), (0, 0, block.len()));
                for (shard, answer) in block.iter().zip(answers[5..].as_chunks::<2>().0) {
                    let [length, bytes] = answer;
                    assert_eq!(length.number() as usize, size);
                    assert!(bytes.matches(shard), "kind {kind}, case {i}");
                }
            }
            KIND_MULTIPLY => {
                let product = gf65536::multiply(number(0) as u16, number(1) as u16);
                assert_eq!(usize::from(product), number(2));
            }
            KIND_SLICE if !is_refused(3) => {
                let (scalar, size) = (number(0), number(1));
                let mut input = vec![0; size];
                api_fill((scalar * 131 + size) as u64 | 1, &mut input);
                let mut output = vec![0; size];
                api_fill(size as u64 * 17 + 13, &mut output);
                // The Go call returns for a scalar of 0 before it checks the length.
                if scalar != 0 {
                    gf65536::multiply_slice_add(scalar as u16, &input, &mut output);
                }
                assert!(answers[4].matches(&output), "slice case {i}");
            }
            KIND_SLICE8 if !is_refused(10) => {
                let size = number(8);
                let mut input = vec![0; size];
                let seed = (size as u64 * 977).wrapping_add(answers[9].number());
                api_fill(seed | 1, &mut input);
                for slot in 0..8 {
                    let mut output = vec![0; size];
                    api_fill((size * 31 + slot + 7) as u64, &mut output);
                    gf65536::multiply_slice_add(number(slot) as u16, &input, &mut output);
                    assert!(answers[11 + slot].matches(&output), "slice8 case {i}");
                }
            }
            _ => continue,
        }
        replayed[usize::from(kind)] += 1;
    }
    println!("records replayed per kind: {replayed:?}");
    assert_eq!(replayed, [0, 0, 5, 5, 4, 96, 21, 3]);
}
