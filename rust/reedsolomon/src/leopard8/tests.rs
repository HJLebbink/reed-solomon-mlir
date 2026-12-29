//! The replay of the records of the Go codec of GF(2^8), and the tests of the locator cache.

use super::*;
use crate::leopard::field::Element;
use crate::leopard::records::{
    self, fnv1a, go_message, without, Codec, Cursor, Expected, Rand, Sample,
};

/// The record tags of `leopard8/records.bin`.
const TAG_TABLE: u8 = 1;
const TAG_DIGEST: u8 = 2;
const TAG_ENCODE: u8 = 3;
const TAG_REBUILD: u8 = 4;
const TAG_ANSWER: u8 = 5;
const TAG_SPLIT: u8 = 6;
const TAG_JOIN: u8 = 7;
const TAG_NEW: u8 = 8;
const TAG_UNSUPPORTED: u8 = 9;

/// The call of an answer record that rebuilds a block of which only shard 0 is left. The other calls of
/// these records test what the caller of this codec checks.
const ANSWER_REBUILD_TOO_FEW: u8 = 3;

/// The coordinates of the block of a record: data shards, parity shards, shard size and case number.
type Coordinates = (usize, usize, usize, usize);

/// The bytes of a data shard of a block.
fn data_shard((data, parity, size, case): Coordinates, shard: usize) -> Vec<u8> {
    let mut label = [0; 16];
    label[0] = TAG_ENCODE;
    label[1..3].copy_from_slice(&(data as u16).to_le_bytes());
    label[3..5].copy_from_slice(&(parity as u16).to_le_bytes());
    label[5..9].copy_from_slice(&(size as u32).to_le_bytes());
    label[10..14].copy_from_slice(&(case as u32).to_le_bytes());
    label[14..16].copy_from_slice(&(shard as u16).to_le_bytes());
    let mut bytes = vec![0; size];
    Rand {
        state: fnv1a(&label),
    }
    .fill(&mut bytes);
    bytes
}

/// The codecs and the last block of a replay. One codec serves every record of its shape, so its cache
/// holds the locators of all earlier records.
#[derive(Default)]
struct Replay {
    codecs: HashMap<(usize, usize), Leopard8>,
    last: Option<(Coordinates, Vec<Vec<u8>>)>,
}

impl Replay {
    /// The codec and the block of a record.
    fn at(&mut self, coordinates: Coordinates) -> (&Leopard8, &[Vec<u8>]) {
        let (data, parity, ..) = coordinates;
        let codec = self
            .codecs
            .entry((data, parity))
            .or_insert_with(|| Leopard8::of(data, parity));
        if self.last.as_ref().is_none_or(|last| last.0 != coordinates) {
            let shards = (0..data).map(|i| data_shard(coordinates, i)).collect();
            self.last = Some((coordinates, codec.block(shards, parity)));
        }
        (codec, &self.last.as_ref().unwrap().1)
    }
}

fn read_shard<'a>(cursor: &mut Cursor<'a>) -> Expected<'a> {
    match cursor.u8() {
        0 => {
            let length = cursor.u32();
            Expected::Bytes(cursor.take(length))
        }
        1 => Expected::Digest(cursor.take(32)),
        kind => panic!("unknown shard kind {kind}"),
    }
}

fn read_shards<'a>(cursor: &mut Cursor<'a>) -> Vec<Expected<'a>> {
    (0..cursor.u16()).map(|_| read_shard(cursor)).collect()
}

fn check_table(kind: u8, want: &[u8]) {
    let tables = u8::tables();
    match kind {
        0 => assert_eq!(tables.exp, want),
        1 => assert_eq!(tables.log, want),
        2 => assert_eq!(tables.skew, want),
        3 => assert_eq!(tables.log_walsh, want),
        4 => assert!(kernel::rows().concat() == want),
        _ => panic!("unknown table kind {kind}"),
    }
}

/// Replays every record that reaches the codec itself. The records of `Split`, `Join` and `Verify`, and
/// those of a list that the caller refuses, belong to the callers of this module.
#[test]
fn records_match() {
    let Some(file) = records::read("leopard8/records.bin") else {
        return;
    };
    let mut cursor = Cursor(&file);
    assert_eq!(cursor.take(9), b"LEO8VEC01");
    let mut replay = Replay::default();
    let mut sample = Sample::default();
    let mut replayed = [0; 10];
    while !cursor.is_done() {
        let tag = cursor.u8();
        match tag {
            TAG_TABLE => {
                let kind = cursor.u8();
                let length = cursor.u32();
                check_table(kind, cursor.take(length));
                replayed[usize::from(tag)] += 1;
                continue;
            }
            TAG_DIGEST => {
                let length = cursor.u32();
                let sample = cursor.take(length);
                assert!(Expected::Digest(cursor.take(32)).matches(sample));
                replayed[usize::from(tag)] += 1;
                continue;
            }
            TAG_NEW => {
                let shape = (cursor.count(), cursor.count());
                let want = cursor.text();
                if let (Some(data), Some(parity)) = shape {
                    let answer = Leopard8::new(data, parity, &Options::new());
                    assert_eq!(go_message(&answer), want, "{data}x{parity}");
                    replayed[usize::from(tag)] += 1;
                }
                continue;
            }
            _ => {}
        }
        let coordinates = (cursor.u16(), cursor.u16(), cursor.u32(), cursor.u32());
        let (data, parity, size, _) = coordinates;
        let is_sampled = sample.picks((data + parity) * size);
        match tag {
            TAG_ENCODE => {
                let want = read_shards(&mut cursor);
                if !is_sampled {
                    continue;
                }
                let (_, block) = replay.at(coordinates);
                assert_eq!(want.len(), parity);
                for (want, got) in want.iter().zip(&block[data..]) {
                    assert!(want.matches(got), "encode {coordinates:?}");
                }
            }
            TAG_REBUILD => {
                // The odd calls rebuild only the data shards.
                let data_only = cursor.u8() % 2 == 1;
                cursor.u8(); // The number of the pass over the same losses.
                let lost: Vec<usize> = (0..cursor.u16()).map(|_| cursor.u16()).collect();
                let want = read_shards(&mut cursor);
                cursor.take(32); // The digest of the shards that the call keeps.
                if !is_sampled {
                    continue;
                }
                let (codec, block) = replay.at(coordinates);
                let rebuilt = codec.restore(block, &lost, data_only).unwrap();
                for (want, &shard) in want.iter().zip(&lost) {
                    let got = rebuilt[shard].as_deref().unwrap_or_default();
                    assert!(
                        want.matches(got),
                        "rebuild {coordinates:?} lost {lost:?} shard {shard}"
                    );
                }
                for (shard, got) in rebuilt.iter().enumerate() {
                    assert!(lost.contains(&shard) || got.as_ref() == Some(&block[shard]));
                }
            }
            TAG_ANSWER => {
                let call = cursor.u8();
                cursor.u8(); // The answer of `Verify`.
                let want = cursor.text();
                if call != ANSWER_REBUILD_TOO_FEW {
                    continue;
                }
                let (codec, block) = replay.at(coordinates);
                let lost: Vec<usize> = (1..data + parity).collect();
                let answer = codec.restore(block, &lost, false);
                assert_eq!(go_message(&answer), want, "{coordinates:?}");
            }
            TAG_SPLIT => {
                for _ in 0..cursor.u16() {
                    cursor.take(8);
                    read_shard(&mut cursor);
                }
                continue;
            }
            TAG_JOIN => {
                cursor.u16();
                read_shard(&mut cursor);
                cursor.text();
                continue;
            }
            TAG_UNSUPPORTED => {
                cursor.text();
                cursor.text();
                continue;
            }
            _ => panic!("unknown record tag {tag}"),
        }
        replayed[usize::from(tag)] += 1;
    }
    println!("records replayed per tag: {replayed:?}");
    if Sample::IS_WHOLE {
        assert_eq!(replayed, [0, 5, 1, 188, 2432, 10, 0, 0, 12, 0]);
    }
}

/// A locator depends on the lost parity shards too, even where the call rebuilds only data shards. A
/// codec that keeps its locators must therefore answer like one that keeps none.
#[test]
fn the_cache_tells_loss_patterns_apart() {
    let cached = Leopard8::of(8, 4);
    let plain = Leopard8::build(8, 4, &Options::new().inversion_cache(false)).unwrap();
    assert!(plain.locators.is_none());
    let shards = (0..8).map(|i| data_shard((8, 4, 128, 0), i)).collect();
    let block = cached.block(shards, 4);
    let patterns: [&[usize]; 5] = [&[0, 8], &[0, 8, 9], &[0], &[0, 1], &[0, 1, 8]];
    for _ in 0..2 {
        for lost in patterns {
            for data_only in [true, false] {
                let kept: Vec<usize> = lost
                    .iter()
                    .copied()
                    .filter(|&shard| data_only && shard >= 8)
                    .collect();
                for codec in [&cached, &plain] {
                    let rebuilt = codec.restore(&block, lost, data_only).unwrap();
                    assert!(rebuilt == without(&block, &kept), "lost {lost:?}");
                }
            }
        }
    }
    let cache = cached.locators.as_ref().unwrap();
    assert_eq!(cache.by_pattern().len(), patterns.len());
}

/// The cache answers a pattern that it holds without work, and never grows past its bound.
#[test]
fn the_cache_is_bounded() {
    let cache = LocatorCache::default();
    for key in 0..3 * MAX_CACHED_PATTERNS as u64 {
        let value = key as u8;
        cache.get(key, || [value].into());
        assert_eq!(
            cache.get(key, || panic!("the cache lost {key}"))[..],
            [value]
        );
        assert!(cache.by_pattern().len() <= MAX_CACHED_PATTERNS);
    }
}

/// A shape of 64 shards fills the key of the cache, and a larger shape keeps no locators.
#[test]
fn a_shape_past_64_shards_keeps_no_locators() {
    assert!(Leopard8::of(48, 16).locators.is_some());
    assert!(Leopard8::of(49, 16).locators.is_none());
    let mut lost = [false; 64];
    lost[0] = true;
    lost[63] = true;
    assert_eq!(pattern_key(&lost), 1 << 63 | 1);
}
