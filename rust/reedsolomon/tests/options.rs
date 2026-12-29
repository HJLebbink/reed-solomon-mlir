//! The answers of the codec under every option, against the records of the Go package.
//!
//! `go/testdata/rs_options.bin` holds what `github.com/klauspost/reedsolomon` answered for each call: the
//! error, and the bytes of the shards. A record names its call by numbers, and this file rebuilds the
//! inputs from those numbers the way `go/rs_options_shared_test.go` does.

mod common;

use common::Rand;
use reedsolomon::{Error, MatrixKind, Options, ReedSolomon};
use sha2::{Digest as _, Sha256};

/// The methods a record names.
const NEW: u8 = 1;
const ENCODE: u8 = 2;
const VERIFY: u8 = 3;
const ENCODE_IDX: u8 = 4;
const UPDATE: u8 = 5;
const RECONSTRUCT: u8 = 6;
const RECONSTRUCT_DATA: u8 = 7;
const RECONSTRUCT_SOME: u8 = 8;

/// The defects a record applies to the inputs of its method.
const SHORT_LIST: u8 = 1;
const WIDE_SHARD: u8 = 2;
const ALL_EMPTY: u8 = 3;
const LOST_ONE: u8 = 4;
const LOST_PARITY: u8 = 5;
const LOST_OVER: u8 = 6;
const LOST_TWO: u8 = 7;
const LOST_SOME: u8 = 8;
const LOST_ALL: u8 = 9;
const BAD_INDEX: u8 = 10;
const FLIPPED: u8 = 11;
const NO_PARITY: u8 = 12;

/// The bytes of the inputs of one shard, by the part the shard plays in the call.
const ROLE_BLOCK: u64 = 0;
const ROLE_WIDE: u64 = 1;
const ROLE_ONE_SHARD: u64 = 2;
const ROLE_CHANGED: u64 = 4;

/// One call of a record.
#[derive(Debug, Clone, Copy)]
struct Case {
    method: u8,
    set: u8,
    data: usize,
    parity: usize,
    size: i32,
    defect: u8,
}

/// The value of one shard that a call left behind.
#[derive(Debug)]
enum Want<'a> {
    /// The shard is missing or empty.
    Empty,
    /// The record pins only the length of the shard.
    Length(usize),
    Bytes(&'a [u8]),
    Digest(&'a [u8]),
}

/// Reads the fields of the record file from its head.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> &'a [u8] {
        let (head, rest) = self.0.split_at(count);
        self.0 = rest;
        head
    }

    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }

    fn u16(&mut self) -> usize {
        usize::from(u16::from_le_bytes(self.take(2).try_into().unwrap()))
    }

    fn i32(&mut self) -> i32 {
        i32::from_le_bytes(self.take(4).try_into().unwrap())
    }

    fn shard(&mut self, pinned: bool) -> Want<'a> {
        if self.u8() == 0 {
            return Want::Empty;
        }
        let flags = self.u8();
        let len = self.i32() as usize;
        match flags {
            1 => Want::Bytes(self.take(len)),
            _ if len == 0 => Want::Empty,
            _ if pinned => Want::Digest(self.take(32)),
            _ => Want::Length(len),
        }
    }
}

/// Folds the numbers of `parts` into a seed, eight bytes per number.
fn seed(parts: &[u64]) -> u64 {
    let bytes: Vec<u8> = parts.iter().flat_map(|part| part.to_le_bytes()).collect();
    common::fnv1a(&bytes)
}

fn drawn(seed: u64, len: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; len];
    Rand { state: seed }.fill(&mut bytes);
    bytes
}

/// The rows of a hand-written matrix. `kind` 0 holds rows of ones, 3 one row too few and 4 rows that are
/// too short. The others hold drawn rows.
fn rows(data: usize, parity: usize, kind: u64) -> Vec<Vec<u8>> {
    let (count, width) = match kind {
        2 => (2 * parity, 2 * data),
        3 => (parity.saturating_sub(1), data),
        4 => (parity, data - 1),
        _ => (parity, data),
    };
    (0..count)
        .map(|row| {
            if kind == 0 {
                return vec![1; width];
            }
            let parts = [data as u64, parity as u64, kind, row as u64, width as u64];
            drawn(seed(&parts), width)
        })
        .collect()
}

/// The options that the number of a set names.
fn options(set: u8, data: usize, parity: usize) -> Options {
    let new = Options::new;
    let custom = |kind| new().custom_matrix(rows(data, parity, kind));
    match set {
        0 => new(),
        1 | 9 => new().matrix(MatrixKind::Cauchy),
        2 | 8 => new().matrix(MatrixKind::Jerasure),
        3 | 10 => new().matrix(MatrixKind::Par1),
        4 => new().fast_one_parity(true),
        5 => new().matrix(MatrixKind::Par1).fast_one_parity(true),
        6 => new().matrix(MatrixKind::Cauchy).fast_one_parity(true),
        7 => new().matrix(MatrixKind::Jerasure).fast_one_parity(true),
        11 => custom(0),
        12 => {
            let cauchy = new().matrix(MatrixKind::Cauchy);
            let codec = ReedSolomon::with_options(data, parity, &cauchy).unwrap();
            let row = |index| codec.matrix_row(index).unwrap().to_vec();
            new().custom_matrix((data..data + parity).map(row).collect())
        }
        13 => custom(1),
        14 => custom(2),
        15 => custom(3),
        16 => custom(4),
        17 => new().inversion_cache(true),
        18 => new().inversion_cache(false),
        19 => new().max_threads(8).min_split_size(512),
        20 => new().max_threads(64).min_split_size(1 << 20),
        21 => new().max_threads(1).min_split_size(64),
        22 => new().max_threads(4).min_split_size(64),
        23 => new().max_threads(0).min_split_size(1024),
        _ => panic!("the records name the unknown option set {set}"),
    }
}

impl Case {
    fn parts(&self) -> [u64; 6] {
        [
            u64::from(self.set),
            // The writer numbers the methods from one, and the seed takes that number.
            u64::from(self.method),
            self.data as u64,
            self.parity as u64,
            self.size as u64,
            u64::from(self.defect),
        ]
    }

    fn bytes(&self, role: u64, shard: usize, len: usize) -> Vec<u8> {
        let mut parts = self.parts().to_vec();
        parts.extend([role, shard as u64]);
        drawn(seed(&parts), len)
    }

    fn block(&self, codec: &ReedSolomon) -> Vec<Vec<u8>> {
        let size = self.size as usize;
        let mut shards: Vec<Vec<u8>> = (0..self.data)
            .map(|index| self.bytes(ROLE_BLOCK, index, size))
            .collect();
        shards.resize(self.data + self.parity, vec![0; size]);
        codec.encode(&mut views(&mut shards)).unwrap();
        shards
    }

    /// The shards that a rebuild case drops.
    fn lost(&self) -> Vec<usize> {
        let total = self.data + self.parity;
        let count = match self.defect {
            LOST_ONE => return vec![0],
            LOST_TWO => return vec![0, 1],
            LOST_SOME => return vec![0, self.data],
            LOST_PARITY => self.parity,
            LOST_OVER => self.parity + 1,
            LOST_ALL => total,
            _ => 0,
        };
        let [set, method, data, parity, size, defect] = self.parts();
        let mut state = seed(&[set, method, data, parity, defect, size, 3]);
        let mut lost = Vec::new();
        while lost.len() < count {
            let mut word = [0u8; 8];
            let mut rand = Rand { state };
            rand.fill(&mut word);
            state = rand.state;
            let candidate = (u64::from_le_bytes(word) % total as u64) as usize;
            if !lost.contains(&candidate) {
                lost.push(candidate);
            }
        }
        lost
    }

    /// Makes the call, and returns its answer and the shards it left behind.
    fn run(&self) -> (Result<bool, Error>, Vec<Vec<u8>>) {
        let options = options(self.set, self.data, self.parity);
        let codec = match ReedSolomon::with_options(self.data, self.parity, &options) {
            Ok(codec) => codec,
            Err(error) => return (Err(error), Vec::new()),
        };
        if self.method == NEW {
            return (Ok(false), Vec::new());
        }
        let size = self.size as usize;
        let total = self.data + self.parity;
        match self.method {
            ENCODE => {
                let mut list = self.block(&codec);
                match self.defect {
                    SHORT_LIST => list.truncate(total - 1),
                    WIDE_SHARD => list[1 % total] = self.bytes(ROLE_WIDE, 1 % total, size + 1),
                    ALL_EMPTY => list.iter_mut().for_each(Vec::clear),
                    _ => {}
                }
                let answer = codec.encode(&mut views(&mut list));
                (answer.map(|()| false), list)
            }
            VERIFY => {
                let mut list = self.block(&codec);
                if self.defect == FLIPPED && self.parity > 0 {
                    list[self.data][0] ^= 0x20;
                }
                let shards: Vec<&[u8]> = list.iter().map(Vec::as_slice).collect();
                (codec.verify(&shards), list)
            }
            ENCODE_IDX => {
                let len = if self.defect == NO_PARITY { 0 } else { size };
                let mut parity = vec![vec![0u8; len]; self.parity];
                let last = self.data - 1;
                let index = last + usize::from(self.defect == BAD_INDEX);
                let shard = self.bytes(ROLE_ONE_SHARD, last, size);
                let answer = codec.encode_idx(&shard, index, &mut views(&mut parity));
                (answer.map(|()| false), parity)
            }
            UPDATE => {
                let mut list = self.block(&codec);
                let changed = 1 % self.data;
                let wide = usize::from(self.defect == WIDE_SHARD);
                let new = self.bytes(ROLE_CHANGED, changed, size + wide);
                let mut new_data: Vec<&[u8]> = vec![&[]; self.data];
                new_data[changed] = &new;
                let (old, parity) = list.split_at_mut(self.data);
                let old: Vec<&[u8]> = old.iter().map(Vec::as_slice).collect();
                let answer = codec.update(&old, &new_data, &mut views(parity));
                if answer.is_ok() && self.parity > 0 {
                    // The Go call leaves the difference of the two versions in the old shard.
                    let old = &mut list[changed];
                    old.iter_mut()
                        .zip(&new)
                        .for_each(|(byte, new)| *byte ^= new);
                }
                (answer.map(|()| false), list)
            }
            RECONSTRUCT | RECONSTRUCT_DATA | RECONSTRUCT_SOME => {
                let mut list: Vec<Option<Vec<u8>>> =
                    self.block(&codec).into_iter().map(Some).collect();
                for index in self.lost() {
                    list[index] = None;
                }
                let answer = match self.method {
                    RECONSTRUCT => codec.reconstruct(&mut list),
                    RECONSTRUCT_DATA => codec.reconstruct_data(&mut list),
                    _ if self.defect == LOST_ONE => {
                        codec.reconstruct_some(&mut list, &vec![true; total])
                    }
                    _ => {
                        let mut required = vec![false; self.data];
                        required[0] = true;
                        codec.reconstruct_some(&mut list, &required)
                    }
                };
                let list = list.into_iter().map(Option::unwrap_or_default);
                (answer.map(|()| false), list.collect())
            }
            method => panic!("the records name the unknown method {method}"),
        }
    }
}

fn views(shards: &mut [Vec<u8>]) -> Vec<&mut [u8]> {
    shards.iter_mut().map(Vec::as_mut_slice).collect()
}

/// The number that a record holds for an error.
fn code(error: Error) -> u8 {
    match error {
        Error::TooFewShards => 1,
        Error::NoShardData => 2,
        Error::ShardSizeMismatch => 3,
        Error::InvalidShardCount => 5,
        Error::InvalidInput => 8,
        Error::SingularMatrix => 13,
        Error::CustomMatrixTooSmall => 14,
        error => panic!("no record names {error:?}"),
    }
}

/// Every call under every option answers what the Go package answered: the error, the parity and the
/// rebuilt shards.
#[test]
fn every_option_answers_like_the_go_package() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../go/testdata/rs_options.bin"
    );
    let Ok(file) = std::fs::read(path) else {
        println!(
            "{path} is not beside this copy of the crate, so the replay has nothing to compare"
        );
        return;
    };
    let mut reader = Reader(&file);
    assert_eq!(reader.take(8), b"RSOPT001");
    let mut records = 0;
    while !reader.0.is_empty() {
        let case = Case {
            method: reader.u8(),
            set: reader.u8(),
            data: reader.u16(),
            parity: reader.u16(),
            size: reader.i32(),
            defect: reader.u8(),
        };
        let want_error = reader.u8();
        let want_ok = reader.u8() != 0;
        let count = reader.u16();
        let want: Vec<Want> = (0..count).map(|_| reader.shard(want_error == 0)).collect();

        let (answer, shards) = case.run();
        // Two errors name a custom matrix that is too small, one per direction.
        let got_error = answer.err().map_or(0, code);
        let want_error = if want_error == 15 { 14 } else { want_error };
        assert_eq!(got_error, want_error, "{case:?} answered {answer:?}");
        assert_eq!(answer.unwrap_or(false), want_ok, "{case:?}");
        assert_eq!(shards.len(), want.len(), "{case:?}");
        for (index, (shard, want)) in shards.iter().zip(&want).enumerate() {
            let equal = match want {
                Want::Empty => shard.is_empty(),
                Want::Length(len) => shard.len() == *len,
                Want::Bytes(bytes) => shard == bytes,
                Want::Digest(digest) => Sha256::digest(shard).as_slice() == *digest,
            };
            assert!(equal, "{case:?}: shard {index} is not {want:?}");
        }
        records += 1;
    }
    assert!(records > 3000, "the file holds only {records} records");
}
