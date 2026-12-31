//! Compares the codec of GF(2^16) with the record `leopard16/vectors.bin`.

use super::common::fnv1a;
use super::*;
use crate::leopard::gf16;
use sha2::{Digest as _, Sha256};
use std::collections::HashMap;

/// The tags of the records.
const TAG_TABLE: u8 = 1;
const TAG_DIGEST: u8 = 2;
const TAG_SAMPLE: u8 = 3;
const TAG_CALL: u8 = 4;

/// The methods, numbered as in the record.
const ENCODE: u8 = 1;
const VERIFY: u8 = 2;
const RECONSTRUCT: u8 = 3;
const RECONSTRUCT_DATA: u8 = 4;
const RECONSTRUCT_SOME: u8 = 5;
const SPLIT: u8 = 6;
const JOIN: u8 = 7;
const SHARD_SIZE_MULTIPLE: u8 = 11;
const NEW: u8 = 12;

/// The one error of a rebuild that the codec finds itself. [`ReedSolomon`] finds the others.
const TOO_FEW_SHARDS: &str = "too few shards given";

/// What fixes the random bytes of a block.
#[derive(Clone, Copy, PartialEq)]
struct Fill {
    method: u8,
    size: usize,
    case: usize,
}

impl Fill {
    fn shard(self, (data, parity): (usize, usize), shard: usize, length: usize) -> Vec<u8> {
        let mut label = [0; 16];
        label[0] = self.method;
        label[1..3].copy_from_slice(&(data as u16).to_le_bytes());
        label[3..5].copy_from_slice(&(parity as u16).to_le_bytes());
        label[5..9].copy_from_slice(&(self.size as u32).to_le_bytes());
        label[9..13].copy_from_slice(&(self.case as u32).to_le_bytes());
        label[13..15].copy_from_slice(&(shard as u16).to_le_bytes());
        let mut rand = Rand {
            state: fnv1a(&label),
        };
        rand.bytes(length)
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

/// Hashes the products of every constant, first those of the low bytes and then those of the high bytes.
fn check_multiply_table(digest: &[u8]) {
    let mut hash = Sha256::new();
    let mut bytes = Vec::new();
    for exponent in 0..=u16::MAX {
        let row = gf16::Row::of(exponent);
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

/// The digest of the shards, each behind its length.
fn list_digest(shards: &Shards) -> Vec<u8> {
    let mut hash = Sha256::new();
    for shard in shards {
        let shard = shard.as_deref().unwrap_or_default();
        hash.update((shard.len() as u32).to_le_bytes());
        hash.update(shard);
    }
    hash.finalize().to_vec()
}

/// The shape, and what fixes the random bytes.
type Coordinates = ((usize, usize), Fill);

#[derive(Default)]
struct Replay {
    codecs: HashMap<(usize, usize), ReedSolomon>,
    last: Option<(Coordinates, Vec<Vec<u8>>)>,
}

impl Replay {
    fn codec(&mut self, shape: (usize, usize)) -> &ReedSolomon {
        self.codecs
            .entry(shape)
            .or_insert_with(|| codec(CodecKind::Leopard16, shape.0, shape.1))
    }

    fn block(&mut self, shape: (usize, usize), fill: Fill) -> &[Vec<u8>] {
        if self
            .last
            .as_ref()
            .is_none_or(|last| last.0 != (shape, fill))
        {
            let shards = (0..shape.0)
                .map(|i| fill.shard(shape, i, fill.size))
                .collect();
            let block = block_of(self.codec(shape), shards);
            self.last = Some(((shape, fill), block));
        }
        &self.last.as_ref().unwrap().1
    }

    /// Compares one call, and returns false for one that does not concern this codec.
    fn call(&mut self, cursor: &mut Cursor, method: u8) -> bool {
        let shape = (cursor.count(), cursor.count());
        cursor.u32(); // the length of a shard, which follows again below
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
        match method {
            NEW => {
                let answer = Leopard::<u16>::new(data, parity, &Options::new());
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
                // A flag other than 0 means a rebuild of the data only.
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
                    // In these records, the parity shards are random too.
                    let draw = |(i, &length)| (length > 0).then(|| fill.shard(shape, i, length));
                    lengths.iter().enumerate().map(draw).collect()
                };
                let answer = rebuild(self.codec(shape), &mut shards, data_only);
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

/// Skips the answer of a call that does not concern this codec.
fn skip_answer(cursor: &mut Cursor, method: u8) {
    match method {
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
                cursor.u8(); // the kind of the table, which is always the same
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
    assert_eq!(replayed, [0, 66, 0, 395, 359, 718, 0, 0, 0, 0, 0, 0, 29]);
}

/// Slices of different lengths, or of a length that is no multiple of 64, are a panic.
#[test]
#[should_panic(expected = "the slices differ in length")]
fn slices_of_two_lengths_are_refused() {
    gf65536::multiply_slice_add(3, &[0; 128], &mut [0; 64]);
}

#[test]
#[should_panic(expected = "whole count of 64 bytes")]
fn slices_below_a_unit_are_refused() {
    gf65536::multiply_slice_add(3, &[0; 63], &mut [0; 63]);
}
