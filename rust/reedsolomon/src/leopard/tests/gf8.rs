//! The replay of the records of the Go codec of GF(2^8).

use super::common::fnv1a;
use super::common::records::Sample;
use super::*;
use crate::leopard::gf8;
use std::collections::HashMap;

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
    let mut rand = Rand {
        state: fnv1a(&label),
    };
    rand.bytes(size)
}

/// The codecs and the last block of a replay. One codec serves every record of its shape, so its cache
/// holds the locators of all earlier records.
#[derive(Default)]
struct Replay {
    codecs: HashMap<(usize, usize), ReedSolomon>,
    last: Option<(Coordinates, Vec<Vec<u8>>)>,
}

impl Replay {
    /// The codec and the block of a record.
    fn at(&mut self, coordinates: Coordinates) -> (&ReedSolomon, &[Vec<u8>]) {
        let (data, parity, ..) = coordinates;
        let codec = self
            .codecs
            .entry((data, parity))
            .or_insert_with(|| codec(CodecKind::Leopard, data, parity));
        if self.last.as_ref().is_none_or(|last| last.0 != coordinates) {
            let shards = (0..data).map(|i| data_shard(coordinates, i)).collect();
            self.last = Some((coordinates, block_of(codec, shards)));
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
        4 => assert!(gf8::rows().concat() == want),
        _ => panic!("unknown table kind {kind}"),
    }
}

/// Replays every record of an encode, of a rebuild and of a new codec.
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
                    let answer = Leopard::<u8>::new(data, parity, &Options::new());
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
                let rebuilt = restore(codec, block, &lost, data_only).unwrap();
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
                let answer = restore(codec, block, &lost, false);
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
