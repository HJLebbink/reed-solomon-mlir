//! The reader of the record files.
//!
//! The Go package `github.com/klauspost/reedsolomon` wrote the record files of `go/testdata`. A record names the
//! inputs of a call by the seed of a generator, and holds the bytes that the call answered.

use sha2::{Digest as _, Sha256};
use std::io::ErrorKind;
use std::path::Path;

/// The bytes of a file of `go/testdata`, or `None` with a message where the file is not beside this
/// copy of the crate.
pub fn read(name: &str) -> Option<Vec<u8>> {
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
pub struct Sample {
    large_blocks: usize,
}

impl Sample {
    /// Whether every record is picked.
    pub const IS_WHOLE: bool = !cfg!(debug_assertions);

    /// Whether the replay runs the next record, whose block holds `bytes` bytes.
    pub fn picks(&mut self, bytes: usize) -> bool {
        if Self::IS_WHOLE || bytes <= 32 << 10 {
            return true;
        }
        self.large_blocks += 1;
        self.large_blocks % 16 == 1
    }
}

/// Reads the fields of a record file one after the other, every integer low byte first. A read past the
/// end of the file panics.
pub struct Cursor<'a>(pub &'a [u8]);

impl<'a> Cursor<'a> {
    pub fn is_done(&self) -> bool {
        self.0.is_empty()
    }

    pub fn take(&mut self, count: usize) -> &'a [u8] {
        let (field, rest) = self.0.split_at(count);
        self.0 = rest;
        field
    }

    fn array<const N: usize>(&mut self) -> [u8; N] {
        self.take(N).try_into().expect("the field has N bytes")
    }

    pub fn u8(&mut self) -> u8 {
        self.array::<1>()[0]
    }

    pub fn u16(&mut self) -> usize {
        usize::from(u16::from_le_bytes(self.array()))
    }

    pub fn u32(&mut self) -> usize {
        u32::from_le_bytes(self.array()) as usize
    }

    pub fn i32(&mut self) -> i32 {
        i32::from_le_bytes(self.array())
    }

    /// A count that the file may hold as a negative number, which answers `None`.
    pub fn count(&mut self) -> Option<usize> {
        usize::try_from(self.i32()).ok()
    }

    pub fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.array())
    }

    /// A text behind its length of 16 bits.
    pub fn text(&mut self) -> &'a str {
        let length = self.u16();
        std::str::from_utf8(self.take(length)).expect("the text is UTF-8")
    }
}

/// The bytes that a record expects: the bytes, or their SHA-256 digest.
#[derive(Debug)]
pub enum Expected<'a> {
    Bytes(&'a [u8]),
    Digest(&'a [u8]),
}

impl Expected<'_> {
    pub fn matches(&self, got: &[u8]) -> bool {
        match self {
            Expected::Bytes(want) => got == *want,
            Expected::Digest(want) => Sha256::digest(got).as_slice() == *want,
        }
    }
}
