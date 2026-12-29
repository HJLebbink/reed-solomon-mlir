//! The replay of the records of the Go codec of GF(2^16).

use super::*;
use crate::leopard::records::{
    self, fnv1a, go_message, without, Codec, Cursor, Expected, Rand, Sample, Shards,
};
use sha2::{Digest as _, Sha256};
use std::collections::HashMap;

/// The record tags of `leopard16/vectors.bin`.
const TAG_TABLE: u8 = 1;
const TAG_DIGEST: u8 = 2;
const TAG_SAMPLE: u8 = 3;
const TAG_CALL: u8 = 4;

/// The methods of the call records.
const ENCODE: u8 = 1;
const VERIFY: u8 = 2;
const RECONSTRUCT: u8 = 3;
const RECONSTRUCT_DATA: u8 = 4;
const RECONSTRUCT_SOME: u8 = 5;
const SPLIT: u8 = 6;
const JOIN: u8 = 7;
const SHARD_SIZE_MULTIPLE: u8 = 11;
const NEW: u8 = 12;

/// The refusal of a rebuild that the codec answers itself. Its caller answers all others.
const TOO_FEW_SHARDS: &str = "too few shards given";

/// The generator that fills the input shards of a record.
#[derive(Clone, Copy, PartialEq)]
struct Fill {
    method: u8,
    size: usize,
    case: usize,
}

impl Fill {
    /// The first `length` bytes of one shard of a record.
    fn shard(self, (data, parity): (usize, usize), shard: usize, length: usize) -> Vec<u8> {
        let mut label = [0; 16];
        label[0] = self.method;
        label[1..3].copy_from_slice(&(data as u16).to_le_bytes());
        label[3..5].copy_from_slice(&(parity as u16).to_le_bytes());
        label[5..9].copy_from_slice(&(self.size as u32).to_le_bytes());
        label[9..13].copy_from_slice(&(self.case as u32).to_le_bytes());
        label[13..15].copy_from_slice(&(shard as u16).to_le_bytes());
        let mut bytes = vec![0; length];
        Rand {
            state: fnv1a(&label),
        }
        .fill(&mut bytes);
        bytes
    }
}

fn check_table(kind: u8, want: &[u8]) {
    let tables = u16::tables();
    let table = match kind {
        0 => &tables.log,
        1 => &tables.exp,
        2 => &tables.skew,
        3 => &tables.log_walsh,
        _ => panic!("unknown table kind {kind}"),
    };
    let bytes: Vec<u8> = table.iter().flat_map(|entry| entry.to_le_bytes()).collect();
    assert!(bytes == want, "table {kind}");
}

/// Compares the products of the low bytes and of the high bytes of every row with their digest.
fn check_multiply_table(digest: &[u8]) {
    let mut hash = Sha256::new();
    let mut bytes = Vec::new();
    for exponent in 0..=u16::MAX {
        let row = kernel::Row::of(exponent);
        bytes.clear();
        for entry in row.low.iter().chain(&row.high) {
            bytes.extend_from_slice(&entry.to_le_bytes());
        }
        hash.update(&bytes);
    }
    assert_eq!(hash.finalize().as_slice(), digest);
}

fn read_shard<'a>(cursor: &mut Cursor<'a>) -> Expected<'a> {
    let length = cursor.u32();
    match cursor.u8() {
        0 => Expected::Bytes(cursor.take(length)),
        1 => Expected::Digest(cursor.take(32)),
        kind => panic!("unknown shard kind {kind}"),
    }
}

/// The digest of a shard list, which hashes the length of each shard in front of its bytes.
fn list_digest(shards: &Shards) -> Vec<u8> {
    let mut hash = Sha256::new();
    for shard in shards {
        let shard = shard.as_deref().unwrap_or_default();
        hash.update((shard.len() as u32).to_le_bytes());
        hash.update(shard);
    }
    hash.finalize().to_vec()
}

/// The coordinates of a block: the shape, and the generator of its data shards.
type Coordinates = ((usize, usize), Fill);

/// The codecs and the last block of a replay.
#[derive(Default)]
struct Replay {
    codecs: HashMap<(usize, usize), Leopard16>,
    last: Option<(Coordinates, Vec<Vec<u8>>)>,
    sample: Sample,
}

impl Replay {
    fn codec(&mut self, shape: (usize, usize)) -> &Leopard16 {
        self.codecs
            .entry(shape)
            .or_insert_with(|| Leopard16::of(shape.0, shape.1))
    }

    /// The block whose data shards a generator draws.
    fn block(&mut self, shape: (usize, usize), fill: Fill) -> &[Vec<u8>] {
        if self
            .last
            .as_ref()
            .is_none_or(|last| last.0 != (shape, fill))
        {
            let shards = (0..shape.0)
                .map(|i| fill.shard(shape, i, fill.size))
                .collect();
            let block = self.codec(shape).block(shards, shape.1);
            self.last = Some(((shape, fill), block));
        }
        &self.last.as_ref().unwrap().1
    }

    /// Replays one call record, and answers whether the record reaches the codec itself. The records of
    /// `Verify`, `Split` and `Join`, and those of a list that the caller refuses, belong to the callers of
    /// this module.
    fn call(&mut self, cursor: &mut Cursor, method: u8) -> bool {
        let shape = (cursor.count(), cursor.count());
        cursor.u32(); // The shard size, which the lengths below repeat.
        let case = cursor.u32();
        let fill = Fill {
            method: cursor.u8(),
            size: cursor.u32(),
            case: cursor.u32(),
        };
        let lengths: Vec<usize> = (0..cursor.u16())
            .flat_map(|_| {
                let count = cursor.u16();
                std::iter::repeat_n(cursor.u32(), count)
            })
            .collect();
        let error = if cursor.u8() == 1 { cursor.text() } else { "" };
        let is_answered = error.is_empty();
        let (Some(data), Some(parity)) = shape else {
            return false;
        };
        let shape = (data, parity);
        let is_sampled = method == NEW || self.sample.picks((data + parity) * fill.size);
        match method {
            ENCODE | RECONSTRUCT | RECONSTRUCT_DATA | RECONSTRUCT_SOME if !is_sampled => {
                if is_answered {
                    skip_answer(cursor, method);
                }
                false
            }
            NEW => {
                let answer = Leopard16::new(data, parity, &Options::new());
                assert_eq!(go_message(&answer), error, "{data}x{parity}");
                if is_answered {
                    let counts = (cursor.u32(), cursor.u32(), cursor.u32());
                    assert_eq!(counts, (data, parity, data + parity));
                }
                true
            }
            ENCODE if is_answered => {
                let block = self.block(shape, fill);
                assert_eq!(cursor.u16(), parity);
                for (i, shard) in block[data..].iter().enumerate() {
                    let want = read_shard(cursor);
                    assert!(want.matches(shard), "{data}x{parity} case {case} shard {i}");
                }
                true
            }
            RECONSTRUCT | RECONSTRUCT_DATA | RECONSTRUCT_SOME => {
                // `ReconstructSome` with a flag other than 0 asks for the data shards only.
                let data_only = method == RECONSTRUCT_DATA
                    || method == RECONSTRUCT_SOME && is_answered && cursor.u8() != 0;
                let is_refused_here = lengths.len() == data + parity && error == TOO_FEW_SHARDS;
                if !is_answered && !is_refused_here {
                    return false;
                }
                let mut shards: Shards = if fill.method == ENCODE {
                    let lost: Vec<usize> =
                        (0..data + parity).filter(|&i| lengths[i] == 0).collect();
                    without(self.block(shape, fill), &lost)
                } else {
                    // The generator draws the parity shards of these records too.
                    let draw = |(i, &length)| (length > 0).then(|| fill.shard(shape, i, length));
                    lengths.iter().enumerate().map(draw).collect()
                };
                let size = lengths.iter().copied().max().unwrap_or(0);
                let answer = self.codec(shape).reconstruct(&mut shards, size, data_only);
                assert_eq!(go_message(&answer), error, "{data}x{parity} case {case}");
                if !is_answered {
                    return true;
                }
                let listed: Vec<usize> = (0..cursor.u16()).map(|_| cursor.u16()).collect();
                assert_eq!(cursor.u16(), listed.len());
                for shard in listed {
                    let got = shards[shard].as_deref().unwrap_or_default();
                    let want = read_shard(cursor);
                    assert!(
                        want.matches(got),
                        "{data}x{parity} case {case} shard {shard}"
                    );
                }
                assert_eq!(list_digest(&shards), cursor.take(32));
                true
            }
            _ => {
                if is_answered {
                    skip_answer(cursor, method);
                }
                false
            }
        }
    }
}

/// Steps over the answer of a call that this module does not carry.
fn skip_answer(cursor: &mut Cursor, method: u8) {
    match method {
        ENCODE => {
            for _ in 0..cursor.u16() {
                read_shard(cursor);
            }
        }
        VERIFY => {
            cursor.u8();
        }
        SPLIT => {
            let bytes = cursor.u16() * cursor.u32();
            let is_digest = cursor.u8() != 0;
            cursor.take(if is_digest { 32 } else { bytes });
        }
        JOIN => {
            cursor.u32();
            read_shard(cursor);
        }
        RECONSTRUCT | RECONSTRUCT_DATA | RECONSTRUCT_SOME => {
            if method == RECONSTRUCT_SOME {
                cursor.u8();
            }
            let lost = cursor.u16();
            cursor.take(2 * lost);
            for _ in 0..cursor.u16() {
                read_shard(cursor);
            }
            cursor.take(32);
        }
        SHARD_SIZE_MULTIPLE => assert_eq!(cursor.u32(), UNIT),
        _ => panic!("method {method} has no answer"),
    }
}

#[test]
fn records_match() {
    let Some(file) = records::read("leopard16/vectors.bin") else {
        return;
    };
    let mut cursor = Cursor(&file);
    assert_eq!(cursor.take(8), b"LEO16V01");
    let mut replay = Replay::default();
    let mut replayed = [0; 13];
    while !cursor.is_done() {
        match cursor.u8() {
            TAG_TABLE => {
                let kind = cursor.u8();
                let length = cursor.u32();
                check_table(kind, cursor.take(length));
            }
            TAG_DIGEST => {
                cursor.u8(); // The kind of the table, which is always the multiply table.
                let label = cursor.u32();
                cursor.take(label);
                check_multiply_table(cursor.take(32));
            }
            TAG_SAMPLE => {
                let length = cursor.u32();
                let sample = cursor.take(length);
                assert!(Expected::Digest(cursor.take(32)).matches(sample));
            }
            TAG_CALL => {
                let method = cursor.u8();
                replayed[usize::from(method)] += usize::from(replay.call(&mut cursor, method));
            }
            tag => panic!("unknown record tag {tag}"),
        }
    }
    println!("calls replayed per method: {replayed:?}");
    if Sample::IS_WHOLE {
        assert_eq!(replayed, [0, 66, 0, 395, 359, 718, 0, 0, 0, 0, 0, 0, 29]);
    }
}

/// The multiplies on their own refuse slices that do not hold the same whole count of units.
#[test]
#[should_panic(expected = "the slices differ in length")]
fn slices_of_two_lengths_are_refused() {
    multiply_slice_add(3, &[0; 128], &mut [0; 64]);
}

#[test]
#[should_panic(expected = "whole count of 64 bytes")]
fn slices_below_a_unit_are_refused() {
    multiply_slice_add(3, &[0; 63], &mut [0; 63]);
}
