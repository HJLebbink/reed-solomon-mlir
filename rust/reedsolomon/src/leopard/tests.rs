//! The tests that both Leopard codecs run, and the replay of `leopard_api.bin`.

use super::field::{self, Element};
use super::kernel::Kernels;
use super::records::{self, without, Codec, Cursor, Expected, Rand};
use super::{Leopard, MIN_CHUNK, UNIT, WORKING_SET};
use crate::leopard16::{self, Leopard16};
use crate::leopard8::Leopard8;
use crate::options::IsaSet;
use crate::{Error, Options};

/// Draws the shapes, the bytes and the losses of a test.
struct Draw(Rand);

impl Draw {
    fn new(seed: u64) -> Self {
        Self(Rand { state: seed })
    }

    /// A number below `end`.
    fn below(&mut self, end: usize) -> usize {
        let mut word = [0; 8];
        self.0.fill(&mut word);
        (u64::from_le_bytes(word) % end as u64) as usize
    }

    fn shards(&mut self, count: usize, size: usize) -> Vec<Vec<u8>> {
        let mut shards = vec![vec![0; size]; count];
        for shard in &mut shards {
            self.0.fill(shard);
        }
        shards
    }

    /// `count` different shards of a block of `total` shards.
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

/// Codes a block and checks that a rebuild gives `lost` back, and that a rebuild of the data shards
/// leaves the lost parity shards missing.
fn assert_round_trip<C: Codec>(
    codec: &C,
    shape: (usize, usize),
    size: usize,
    lost: &[usize],
    draw: &mut Draw,
) {
    let (data, parity) = shape;
    let block = codec.block(draw.shards(data, size), parity);
    let context = || format!("{data}x{parity}, size {size}, lost {lost:?}");
    let rebuilt = codec.restore(&block, lost, false).unwrap();
    assert!(rebuilt == without(&block, &[]), "{}", context());
    let lost_parity: Vec<usize> = lost.iter().copied().filter(|&i| i >= data).collect();
    let rebuilt = codec.restore(&block, lost, true).unwrap();
    assert!(rebuilt == without(&block, &lost_parity), "{}", context());
}

/// A codec gives back what a block lost, for any shape, shard size and loss pattern. One codec serves
/// all sizes of a shape, so a small call follows larger ones.
fn assert_random_round_trips<C: Codec>(seed: u64, max_data: usize, max_parity: usize) {
    let mut draw = Draw::new(seed);
    for _ in 0..40 {
        let shape = (1 + draw.below(max_data), 1 + draw.below(max_parity));
        let codec = C::of(shape.0, shape.1);
        for units in [1 + draw.below(20), 1, 1 + draw.below(3)] {
            let count = 1 + draw.below(shape.1);
            let lost = draw.losses(shape.0 + shape.1, count);
            assert_round_trip(&codec, shape, units * UNIT, &lost, &mut draw);
        }
    }
}

#[test]
fn random_shapes_round_trip_in_gf8() {
    assert_random_round_trips::<Leopard8>(1, 128, 32);
    assert_random_round_trips::<Leopard8>(2, 8, 64);
}

#[test]
fn random_shapes_round_trip_in_gf16() {
    assert_random_round_trips::<Leopard16>(3, 128, 32);
    assert_random_round_trips::<Leopard16>(4, 8, 64);
}

/// The shapes at the edges of the transforms: one shard on a side, more parity than data, counts on
/// both sides of a power of two, and the largest shapes of GF(2^8). Each loses as many shards as it has
/// parity shards.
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
    for shape in shapes {
        let lost = draw.losses(shape.0 + shape.1, shape.1);
        assert_round_trip(
            &Leopard8::of(shape.0, shape.1),
            shape,
            128,
            &lost,
            &mut draw,
        );
        assert_round_trip(
            &Leopard16::of(shape.0, shape.1),
            shape,
            128,
            &lost,
            &mut draw,
        );
    }
}

/// Shapes that only GF(2^16) holds come back after as many losses as parity shards, over shard sizes from
/// one unit to more than one chunk.
#[test]
fn wide_shapes_round_trip() {
    let mut draw = Draw::new(6);
    for ((data, parity), sizes) in [
        ((250, 8), &[(64 << 10) + 64, 64, 4096, 128][..]),
        ((200, 300), &[4096, 64, 128]),
        ((1000, 200), &[128, 64]),
        ((3000, 1000), &[64]),
    ] {
        let codec = Leopard16::of(data, parity);
        for &size in sizes {
            let block = codec.block(draw.shards(data, size), parity);
            let lost = draw.losses(data + parity, parity);
            let rebuilt = codec.restore(&block, &lost, false).unwrap();
            assert!(
                rebuilt == without(&block, &[]),
                "{data}x{parity}, size {size}"
            );
        }
    }
}

/// A shard of several chunks codes to the same bytes as its parts, because a unit depends only on the
/// same unit of the other shards.
fn assert_chunks_are_independent<C: Codec>(size: usize) {
    let mut draw = Draw::new(7);
    let (data, parity) = (5, 3);
    let codec = C::of(data, parity);
    let long = codec.block(draw.shards(data, size), parity);
    let short_size = size - UNIT;
    let short_data = long[..data]
        .iter()
        .map(|shard| shard[..short_size].to_vec())
        .collect();
    let short = codec.block(short_data, parity);
    for (short, long) in short.iter().zip(&long) {
        assert!(short[..] == long[..short_size]);
    }
    let rebuilt = codec.restore(&long, &[0, 4, 6], false).unwrap();
    assert!(rebuilt == without(&long, &[]));
}

#[test]
fn long_shards_code_like_their_parts() {
    assert_chunks_are_independent::<Leopard8>((64 << 10) + 3 * UNIT);
    assert_chunks_are_independent::<Leopard16>((128 << 10) + 3 * UNIT);
}

/// A rebuild with one loss too many is refused, and the list stays as the caller handed it over.
fn assert_one_loss_too_many_is_refused<C: Codec>() {
    let mut draw = Draw::new(8);
    let (data, parity) = (6, 3);
    let codec = C::of(data, parity);
    let block = codec.block(draw.shards(data, 64), parity);
    let mut shards = without(&block, &[0, 2, 7, 8]);
    shards[2] = Some(Vec::with_capacity(64));
    let before = shards.clone();
    for data_only in [false, true] {
        let answer = codec.reconstruct(&mut shards, 64, data_only);
        assert_eq!(answer, Err(Error::TooFewShards));
        assert!(shards == before);
    }
}

#[test]
fn one_loss_too_many_is_refused() {
    assert_one_loss_too_many_is_refused::<Leopard8>();
    assert_one_loss_too_many_is_refused::<Leopard16>();
}

/// A rebuild with nothing to fill succeeds, even where too few shards are left to rebuild the rest.
fn assert_nothing_to_rebuild_is_no_error<C: Codec>() {
    let mut draw = Draw::new(9);
    let codec = C::of(4, 2);
    let block = codec.block(draw.shards(4, 64), 2);
    assert!(codec.restore(&block, &[], false).unwrap() == without(&block, &[]));
    assert!(codec.restore(&block, &[4, 5], true).unwrap() == without(&block, &[4, 5]));
}

#[test]
fn nothing_to_rebuild_is_no_error() {
    assert_nothing_to_rebuild_is_no_error::<Leopard8>();
    assert_nothing_to_rebuild_is_no_error::<Leopard16>();
}

/// A rebuilt shard keeps the memory of an empty `Vec` that has the room, and gets new memory where the
/// room is too small.
fn assert_rebuilt_shards_reuse_memory<C: Codec>() {
    let mut draw = Draw::new(10);
    let (size, codec) = (192, C::of(4, 2));
    let block = codec.block(draw.shards(4, size), 2);
    let mut shards = without(&block, &[1, 5]);
    let roomy = Vec::with_capacity(size);
    let address = roomy.as_ptr();
    shards[1] = Some(roomy);
    shards[5] = Some(Vec::with_capacity(size - 1));
    codec.reconstruct(&mut shards, size, false).unwrap();
    assert!(shards == without(&block, &[]));
    assert_eq!(shards[1].as_ref().unwrap().as_ptr(), address);
}

#[test]
fn rebuilt_shards_reuse_memory() {
    assert_rebuilt_shards_reuse_memory::<Leopard8>();
    assert_rebuilt_shards_reuse_memory::<Leopard16>();
}

/// One codec serves several threads at the same time.
fn assert_threads_share_a_codec<C: Codec>() {
    let codec = C::of(10, 4);
    std::thread::scope(|scope| {
        for seed in 0..4 {
            let codec = &codec;
            scope.spawn(move || {
                let mut draw = Draw::new(seed);
                for units in [9, 1, 4] {
                    let lost = draw.losses(14, 4);
                    assert_round_trip(codec, (10, 4), units * UNIT, &lost, &mut draw);
                }
            });
        }
    });
}

#[test]
fn threads_share_a_codec() {
    assert_threads_share_a_codec::<Leopard8>();
    assert_threads_share_a_codec::<Leopard16>();
}

/// A count that overflows is an error, not a panic.
#[test]
fn oversized_shapes_are_refused() {
    let options = Options::new();
    for (data, parity) in [(usize::MAX, 1), (1, usize::MAX), (usize::MAX, usize::MAX)] {
        let answer = Leopard8::new(data, parity, &options).map(|_| ());
        assert_eq!(answer, Err(Error::TooManyShards));
        let answer = Leopard16::new(data, parity, &options).map(|_| ());
        assert_eq!(answer, Err(Error::TooManyShards));
    }
}

/// A chunk is a whole count of units, and the buffers of a pass stay within the working set wherever
/// the smallest chunk allows it.
#[test]
fn a_chunk_is_a_whole_count_of_units() {
    let max_chunk = 64 << 10;
    let kernels = Kernels::allowed(IsaSet::default());
    let codec = Leopard::<u16>::new(1, 1, max_chunk, kernels).unwrap();
    for buffers in (1..=17).map(|bits| 1 << bits) {
        for size in (UNIT..max_chunk + 3 * UNIT).step_by(UNIT) {
            let chunk = codec.chunk(size, buffers);
            assert!(chunk > 0 && chunk <= size && chunk % UNIT == 0);
            assert!(chunk <= MIN_CHUNK || chunk * buffers <= WORKING_SET);
        }
    }
}

/// The locator over the positions of a rebuild names the same factors as the transforms over the whole
/// field, which define it. The exponents 0 and the order name one factor.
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

/// The record kinds of `leopard_api.bin` that a codec of this crate answers.
const KIND_ENCODE: u8 = 2;
const KIND_RECONSTRUCT: u8 = 3;
const KIND_WORK: u8 = 4;
const KIND_MULTIPLY: u8 = 5;
const KIND_SLICE: u8 = 6;
const KIND_SLICE8: u8 = 7;

/// The codec of a block case of `leopard_api.bin`.
#[derive(Clone, Copy)]
enum Field {
    Gf8,
    Gf16,
}

/// The block cases of `leopard_api.bin`: the index in its table, the two shard counts, the shard size
/// and the codec. The other cases of the table belong to the matrix codec, or hold a shard size that a
/// Leopard codec never sees.
const BLOCK_CASES: [(usize, usize, usize, usize, Field); 5] = [
    (4, 12, 4, 4096, Field::Gf16),
    (6, 300, 28, 4096, Field::Gf16),
    (7, 300, 28, 128, Field::Gf16),
    (8, 12, 4, 4096, Field::Gf8),
    (10, 60, 20, 4096, Field::Gf8),
];

/// The allocator cases that hand out usable memory: the index in the table, the codec, and whether the
/// case is a rebuild. All of them code a 12x4 block with shards of 4096 bytes.
const WORK_CASES: [(usize, Field, bool); 4] = [
    (0, Field::Gf16, false),
    (1, Field::Gf16, true),
    (6, Field::Gf8, false),
    (7, Field::Gf8, true),
];

/// One field of a record of `leopard_api.bin`.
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

/// Fills `bytes` the way the writer of `leopard_api.bin` does: one draw per byte.
fn api_fill(seed: u64, bytes: &mut [u8]) {
    let mut rand = Rand { state: seed };
    for byte in bytes {
        let mut word = [0; 8];
        rand.fill(&mut word);
        *byte = word[3];
    }
}

/// The bytes that every shard of a block case holds after its call.
fn api_block<C: Codec>(data: usize, parity: usize, size: usize, rebuild: bool) -> Vec<Vec<u8>> {
    let mut shards = vec![vec![0; size]; data];
    for (i, shard) in shards.iter_mut().enumerate() {
        let seed = data * 40503 + parity * 7919 + size * 131 + i * 31;
        api_fill(seed as u64 | 1, shard);
    }
    if !rebuild {
        return C::of(data, parity).block(shards, parity);
    }
    // The writer rebuilds a block whose parity shards were never coded, so they hold zeros. It drops one
    // data shard and two parity shards.
    shards.resize(data + parity, vec![0; size]);
    let lost = [1, data, data + parity - 1];
    let rebuilt = C::of(data, parity).restore(&shards, &lost, false).unwrap();
    rebuilt.into_iter().map(Option::unwrap).collect()
}

/// Replays the records of `leopard_api.bin` that reach a Leopard codec or its multiplies.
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
                let Some((data, parity, size, field, rebuild)) = case else {
                    continue;
                };
                let block = match field {
                    Field::Gf8 => api_block::<Leopard8>(data, parity, size, rebuild),
                    Field::Gf16 => api_block::<Leopard16>(data, parity, size, rebuild),
                };
                // The fields of a shard follow the two errors, their messages and the shard count.
                assert_eq!((number(0), number(2), number(4)), (0, 0, block.len()));
                for (shard, answer) in block.iter().zip(answers[5..].chunks_exact(2)) {
                    assert_eq!(answer[0].number() as usize, size);
                    assert!(answer[1].matches(shard), "kind {kind}, case {i}");
                }
            }
            KIND_MULTIPLY => {
                let product = leopard16::multiply(number(0) as u16, number(1) as u16);
                assert_eq!(usize::from(product), number(2));
            }
            KIND_SLICE if !is_refused(3) => {
                let (scalar, size) = (number(0), number(1));
                let mut input = vec![0; size];
                api_fill((scalar * 131 + size) as u64 | 1, &mut input);
                let mut output = vec![0; size];
                api_fill(size as u64 * 17 + 13, &mut output);
                // The Go call answers a scalar of 0 before it looks at the length.
                if scalar != 0 {
                    leopard16::multiply_slice_add(scalar as u16, &input, &mut output);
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
                    leopard16::multiply_slice_add(number(slot) as u16, &input, &mut output);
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
