//! Compares the codec against the vectors the Go package wrote.
//!
//! `testdata/vectors.bin` holds the field tables of the Go package. The file holds the parity shards
//! the package computes for every shape, shard size and matrix kind, and the block it reconstructs
//! for every lost shard set. This test rebuilds each case in Rust and compares the bytes. A shard of
//! a record holds its bytes, or its SHA-256 digest when the shard is too big to commit.
//!
//! `cargo xtask vectors` runs the Go test that writes the file.

mod common;

use common::records::{Cursor, Expected};
use common::{Rand, fnv1a, refs, views, without};
use reedsolomon::{MatrixKind, Options, ReedSolomon, TableKernel, gf256};

/// The file the Go test writes.
static FILE: &[u8] = include_bytes!("../testdata/vectors.bin");

/// The bytes that start the file.
const MAGIC: &[u8] = b"RSVEC001";

/// One record of the file.
enum Record<'a> {
    /// A field table: its kind and its bytes.
    Table(u8, &'a [u8]),
    /// The parity shards of a block, or the whole block after a rebuild of the shards that `lost` names.
    Block {
        block: Block,
        lost: Option<Vec<usize>>,
        shards: Vec<Expected<'a>>,
    },
    /// A payload, and the digest that the Go package computed for it.
    Digest(&'a [u8], Expected<'a>),
}

/// The shape, size and matrix kind of a block, which also seed the generator of its data shards.
#[derive(Debug, Clone, Copy)]
struct Block {
    data: usize,
    parity: usize,
    size: usize,
    matrix: u8,
    case: usize,
}

/// The records of the file, in order.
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
    /// The portable codec of the block, and the block with the parity that this codec computes.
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

    /// The bytes of one data shard. The Go test that wrote the file runs the same arithmetic on the same label:
    /// the tag of an encode record, the fields of the block and the index of the shard.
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

/// Requires `got` to hold the shards that a record expects.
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

/// The digest implementation has to agree with the one that wrote the file, or a digest of a big shard would
/// prove nothing.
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

/// The parity shards of a block come from this codec, which the encode records compare with the Go package.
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
