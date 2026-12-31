//! Reads the records in `go/testdata`, which the Go tests wrote.

use sha2::{Digest as _, Sha256};
use std::io::ErrorKind;
use std::path::Path;

/// The bytes of a file, or `None` where the crate stands without the Go package beside it.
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

/// Reads a record field by field. All numbers are little endian. Reading behind the end panics.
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

    /// `None` for a negative number.
    pub fn count(&mut self) -> Option<usize> {
        usize::try_from(self.i32()).ok()
    }

    pub fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.array())
    }

    pub fn text(&mut self) -> &'a str {
        let length = self.u16();
        std::str::from_utf8(self.take(length)).expect("the text is UTF-8")
    }
}

/// An answer in full, or its SHA-256 digest.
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
