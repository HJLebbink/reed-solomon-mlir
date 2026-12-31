//! Compares the tables, encodes and rebuilds of the crate with `go/testdata/vectors.bin`, which holds those of
//! the Go package. `go/vectors_test.go` describes the file.

mod common;

use common::records::{Cursor, Expected};
use common::{Rand, fnv1a, refs, views, without};
use reed_solomon_mlir::{MatrixKind, Options, ReedSolomon, TableKernel, gf256};

static FILE: &[u8] = include_bytes!("../../../go/testdata/vectors.bin");

const MAGIC: &[u8] = b"RSVEC001";

enum Record<'a> {
    /// The kind of the table, and the table.
    Table(u8, &'a [u8]),
    /// The parity after an encode, or the whole block after the shards `lost` were rebuilt.
    Block {
        block: Block,
        lost: Option<Vec<usize>>,
        shards: Vec<Expected<'a>>,
    },
    /// A text, and its digest as the Go package computes it.
    Digest(&'a [u8], Expected<'a>),
}

/// These fields also fix the random data shards.
#[derive(Debug, Clone, Copy)]
struct Block {
    data: usize,
    parity: usize,
    size: usize,
    matrix: u8,
    case: usize,
}

fn records() -> impl Iterator<Item = Record<'static>> {
    let mut file = Cursor(FILE);
    assert_eq!(file.take(MAGIC.len()), MAGIC, "not a vector file");
    std::iter::from_fn(move || (!file.is_done()).then(|| record(&mut file)))
}

fn record<'a>(file: &mut Cursor<'a>) -> Record<'a> {
    match file.u8() {
        1 => {
            let kind = file.u8();
            let length = file.u32();
            Record::Table(kind, file.take(length))
        }
        tag @ (2 | 3) => {
            let block = Block {
                data: file.u16(),
                parity: file.u16(),
                size: file.u32(),
                matrix: file.u8(),
                case: file.u32(),
            };
            let lost = (tag == 3).then(|| (0..file.u16()).map(|_| file.u16()).collect());
            let count = block.parity + if lost.is_some() { block.data } else { 0 };
            let shards = (0..count).map(|_| expected_shard(file)).collect();
            Record::Block {
                block,
                lost,
                shards,
            }
        }
        4 => {
            let length = file.u32();
            Record::Digest(file.take(length), Expected::Digest(file.take(32)))
        }
        tag => panic!("unknown record tag {tag}"),
    }
}

fn expected_shard<'a>(file: &mut Cursor<'a>) -> Expected<'a> {
    match file.u8() {
        0 => {
            let length = file.u32();
            Expected::Bytes(file.take(length))
        }
        1 => Expected::Digest(file.take(32)),
        tag => panic!("unknown shard tag {tag}"),
    }
}

impl Block {
    /// The codec without machine code, and the block with its parity.
    fn coded(&self) -> (ReedSolomon, Vec<Vec<u8>>) {
        let kind = match self.matrix {
            0 => MatrixKind::Vandermonde,
            1 => MatrixKind::Cauchy,
            other => panic!("unknown matrix kind {other}"),
        };
        let options = Options::new().matrix(kind);
        let kernel = Box::new(TableKernel);
        let codec = ReedSolomon::with_kernel(self.data, self.parity, &options, kernel).unwrap();
        let mut shards: Vec<Vec<u8>> = (0..self.data).map(|shard| self.data_shard(shard)).collect();
        shards.resize(self.data + self.parity, vec![0; self.size]);
        codec.encode(&mut views(&mut shards)).unwrap();
        (codec, shards)
    }

    /// The random bytes of a data shard. The Go test computes the same seed, so the order of the fields is part of the
    /// format.
    fn data_shard(&self, shard: usize) -> Vec<u8> {
        let mut label = vec![2];
        label.extend((self.data as u16).to_le_bytes());
        label.extend((self.parity as u16).to_le_bytes());
        label.extend((self.size as u32).to_le_bytes());
        label.push(self.matrix);
        label.extend((self.case as u32).to_le_bytes());
        label.extend((shard as u16).to_le_bytes());
        let state = fnv1a(&label);
        Rand { state }.bytes(self.size)
    }
}

fn compare(block: &Block, lost: &[usize], got: &[&[u8]], want: &[Expected]) {
    assert_eq!(got.len(), want.len(), "{block:?}");
    for (index, (got, want)) in got.iter().zip(want).enumerate() {
        assert!(
            want.matches(got),
            "shard {index} of the record of {block:?}, lost {lost:?}, differs"
        );
    }
}

#[test]
fn field_tables_match_the_go_package() {
    let mut kinds = Vec::new();
    for record in records() {
        let Record::Table(kind, bytes) = record else {
            continue;
        };
        let table: &[u8] = match kind {
            0 => &gf256::LOG_TABLE,
            1 => &gf256::EXP_TABLE,
            2 => &gf256::INV_TABLE,
            3 => gf256::MUL_TABLE.as_flattened(),
            other => panic!("unknown table kind {other}"),
        };
        assert_eq!(bytes, table, "table {kind}");
        kinds.push(kind);
    }
    assert_eq!(kinds, [0, 1, 2, 3]);
}

/// If the digests differed, every comparison of a large shard would be worthless.
#[test]
fn digest_implementation_matches_the_go_package() {
    let samples = records().filter(|record| match record {
        Record::Digest(payload, digest) => {
            assert!(digest.matches(payload));
            true
        }
        _ => false,
    });
    assert_eq!(samples.count(), 1);
}

#[test]
fn encode_matches_the_go_package() {
    let mut checked = 0;
    for record in records() {
        if let Record::Block {
            block,
            lost: None,
            shards: want,
        } = record
        {
            let (_, shards) = block.coded();
            compare(&block, &[], &refs(&shards[block.data..]), &want);
            checked += 1;
        }
    }
    assert!(checked > 1000, "only {checked} encode records in the file");
}

/// The parity comes from this crate. The test of the encodes compares it with the Go package.
#[test]
fn reconstruct_matches_the_go_package() {
    let mut checked = 0;
    for record in records() {
        if let Record::Block {
            block,
            lost: Some(lost),
            shards: want,
        } = record
        {
            assert!(!lost.is_empty() && lost.len() <= block.parity);
            let (codec, shards) = block.coded();
            let mut shards = without(&shards, &lost);
            codec.reconstruct(&mut shards).unwrap();
            let shards: Vec<&[u8]> = shards.iter().flatten().map(Vec::as_slice).collect();
            compare(&block, &lost, &shards, &want);
            checked += 1;
        }
    }
    assert!(
        checked > 1000,
        "only {checked} reconstruct records in the file"
    );
}
