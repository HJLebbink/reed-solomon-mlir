//! What the tests of the two Leopard codecs share: the reader of the record files, and a block codec
//! that owns its shards.
//!
//! The Go package `github.com/klauspost/reedsolomon` wrote the record files of `go/testdata`. A record
//! names the inputs of a call by the seed of a generator, and holds the bytes that the call answered.

#[path = "../../tests/common/mod.rs"]
mod common;

use crate::leopard16::Leopard16;
use crate::leopard8::Leopard8;
use crate::shard::{fill_lost, holds_bytes};
use crate::{Error, Options, Shard};
pub(crate) use common::{fnv1a, Rand};
use sha2::{Digest as _, Sha256};
use std::io::ErrorKind;
use std::path::Path;

/// The bytes of a file of `go/testdata`, or `None` with a message where the file is not beside this
/// copy of the crate.
pub(crate) fn read(name: &str) -> Option<Vec<u8>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../go/testdata")
        .join(name);
    match std::fs::read(&path) {
        Ok(bytes) => Some(bytes),
        Err(error) if error.kind() == ErrorKind::NotFound => {
            println!("skipped: {} is absent", path.display());
            None
        }
        Err(error) => panic!("{}: {error}", path.display()),
    }
}

/// Picks the records that a replay runs. A release build runs all of them, for which a dev build needs
/// more than a minute. A dev build runs every record of a small block, and one in 16 of the others.
#[derive(Default)]
pub(crate) struct Sample {
    large_blocks: usize,
}

impl Sample {
    /// Whether every record is picked.
    pub(crate) const IS_WHOLE: bool = !cfg!(debug_assertions);

    /// Whether the replay runs the next record, whose block holds `bytes` bytes.
    pub(crate) fn picks(&mut self, bytes: usize) -> bool {
        if Self::IS_WHOLE || bytes <= 32 << 10 {
            return true;
        }
        self.large_blocks += 1;
        self.large_blocks % 16 == 1
    }
}

/// Reads the fields of a record file one after the other, every integer low byte first. A read past the
/// end of the file panics.
pub(crate) struct Cursor<'a>(pub(crate) &'a [u8]);

impl<'a> Cursor<'a> {
    pub(crate) fn is_done(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn take(&mut self, count: usize) -> &'a [u8] {
        let (field, rest) = self.0.split_at(count);
        self.0 = rest;
        field
    }

    fn array<const N: usize>(&mut self) -> [u8; N] {
        self.take(N).try_into().expect("the field has N bytes")
    }

    pub(crate) fn u8(&mut self) -> u8 {
        self.array::<1>()[0]
    }

    pub(crate) fn u16(&mut self) -> usize {
        usize::from(u16::from_le_bytes(self.array()))
    }

    pub(crate) fn u32(&mut self) -> usize {
        u32::from_le_bytes(self.array()) as usize
    }

    /// A count that the file may hold as a negative number, which answers `None`.
    pub(crate) fn count(&mut self) -> Option<usize> {
        usize::try_from(i32::from_le_bytes(self.array())).ok()
    }

    pub(crate) fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.array())
    }

    /// A text behind its length of 16 bits.
    pub(crate) fn text(&mut self) -> &'a str {
        let length = self.u16();
        std::str::from_utf8(self.take(length)).expect("the text is UTF-8")
    }
}

/// The bytes that a record expects: the bytes, or their SHA-256 digest.
#[derive(Debug)]
pub(crate) enum Expected<'a> {
    Bytes(&'a [u8]),
    Digest(&'a [u8]),
}

impl Expected<'_> {
    pub(crate) fn matches(&self, got: &[u8]) -> bool {
        match self {
            Expected::Bytes(want) => got == *want,
            Expected::Digest(want) => Sha256::digest(got).as_slice() == *want,
        }
    }
}

/// The message that the Go package gives for an error that a Leopard codec answers itself.
pub(crate) fn go_message<T>(result: &Result<T, Error>) -> &'static str {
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

/// A shard list of a rebuild, where `None` is a missing shard.
pub(crate) type Shards = Vec<Option<Vec<u8>>>;

/// The calls of a Leopard codec, for the tests that both codecs run.
pub(crate) trait Codec: Sized + Send + Sync {
    fn build(data: usize, parity: usize, options: &Options) -> Result<Self, Error>;
    fn encode(&self, data: &[&[u8]], parity: &mut [&mut [u8]]);
    fn rebuild_list(&self, shards: &mut [Shard], size: usize);
    fn data_shards(&self) -> usize;

    /// Rebuilds the missing shards of a list, or only its data shards, as `ReedSolomon` does.
    fn reconstruct(&self, shards: &mut Shards, size: usize, data_only: bool) -> Result<(), Error> {
        let last = if data_only {
            self.data_shards()
        } else {
            shards.len()
        };
        if shards[..last].iter().all(holds_bytes) {
            return Ok(());
        }
        fill_lost(
            shards,
            size,
            |index| index < last,
            |list| {
                if list.iter().filter(|shard| shard.is_present()).count() < self.data_shards() {
                    return Err(Error::TooFewShards);
                }
                self.rebuild_list(list, size);
                Ok(())
            },
        )
    }

    /// The codec of a shape with the default options.
    fn of(data: usize, parity: usize) -> Self {
        match Self::build(data, parity, &Options::new()) {
            Ok(codec) => codec,
            Err(error) => panic!("{data}x{parity}: {error}"),
        }
    }

    /// The whole block of `data`: the data shards, followed by their parity shards.
    fn block(&self, mut data: Vec<Vec<u8>>, parity: usize) -> Vec<Vec<u8>> {
        // The parity shards start with other bytes than 0, because an encode must not read them.
        let mut coded = vec![vec![0x5a; data[0].len()]; parity];
        let inputs: Vec<&[u8]> = data.iter().map(Vec::as_slice).collect();
        let mut outputs: Vec<&mut [u8]> = coded.iter_mut().map(Vec::as_mut_slice).collect();
        self.encode(&inputs, &mut outputs);
        data.append(&mut coded);
        data
    }

    /// The shards of `block` after a rebuild that started without the shards of `lost`.
    fn restore(&self, block: &[Vec<u8>], lost: &[usize], data_only: bool) -> Result<Shards, Error> {
        let mut shards = without(block, lost);
        self.reconstruct(&mut shards, block[0].len(), data_only)?;
        Ok(shards)
    }
}

impl Codec for Leopard8 {
    fn build(data: usize, parity: usize, options: &Options) -> Result<Self, Error> {
        Leopard8::new(data, parity, options)
    }

    fn encode(&self, data: &[&[u8]], parity: &mut [&mut [u8]]) {
        self.encode(data, parity);
    }

    fn rebuild_list(&self, shards: &mut [Shard], size: usize) {
        self.rebuild(shards, size);
    }

    fn data_shards(&self) -> usize {
        self.codec.data_shards
    }
}

impl Codec for Leopard16 {
    fn build(data: usize, parity: usize, options: &Options) -> Result<Self, Error> {
        Leopard16::new(data, parity, options)
    }

    fn encode(&self, data: &[&[u8]], parity: &mut [&mut [u8]]) {
        self.encode(data, parity);
    }

    fn rebuild_list(&self, shards: &mut [Shard], size: usize) {
        self.rebuild(shards, size);
    }

    fn data_shards(&self) -> usize {
        self.codec.data_shards
    }
}

/// The shards of `block`, with `None` for the ones that `lost` names.
pub(crate) fn without(block: &[Vec<u8>], lost: &[usize]) -> Shards {
    block
        .iter()
        .enumerate()
        .map(|(shard, bytes)| (!lost.contains(&shard)).then(|| bytes.clone()))
        .collect()
}
