//! Compares the codec against the vectors the Go package wrote.
//!
//! `testdata/vectors.bin` holds the field tables of the Go package. The file holds the parity shards
//! the package computes for every shape, shard size and matrix kind, and the block it reconstructs
//! for every lost shard set. This test rebuilds each case in Rust and compares the bytes. A shard of
//! a record holds its bytes, or its SHA-256 digest when the shard is too big to commit.
//!
//! `cargo xtask vectors` runs the Go test that writes the file.

mod common;

use std::fmt::Write as _;

use common::{Rand, fnv1a};
use reedsolomon::ReedSolomon;
use reedsolomon::TableKernel;
use reedsolomon::{MatrixKind, Options};
use sha2::{Digest as _, Sha256};

/// The file the Go test writes, relative to this crate.
const VECTOR_FILE: &str = "testdata/vectors.bin";

/// The bytes that start the file.
const MAGIC: &[u8] = b"RSVEC001";

/// The largest shard the file stores as bytes.
const INLINE_LIMIT: usize = 512;

// The record tags and the table kinds of the file.
const RECORD_TABLE: u8 = 1;
const RECORD_ENCODE: u8 = 2;
const RECORD_RECONSTRUCT: u8 = 3;
const RECORD_DIGEST_SAMPLE: u8 = 4;
const TABLE_LOG: u8 = 0;
const TABLE_EXP: u8 = 1;
const TABLE_INV: u8 = 2;
const TABLE_MUL: u8 = 3;
const MATRIX_DEFAULT: u8 = 0;
const MATRIX_CAUCHY: u8 = 1;

/// The shape, size and matrix kind of a record, which is also the seed of its input generator.
#[derive(Debug, Clone, Copy)]
struct Header {
    tag: u8,
    data: usize,
    parity: usize,
    size: usize,
    matrix: u8,
    case: u32,
}

/// The expected bytes of one shard.
#[derive(Debug, Clone)]
enum Expect {
    Bytes(Vec<u8>),
    Digest([u8; 32]),
}

/// One record of the file.
struct Record {
    header: Header,
    /// The lost shard indices of a reconstruct record.
    lost: Vec<usize>,
    /// The expected shards: the parity shards of an encode record, the whole block of a
    /// reconstruct record.
    shards: Vec<Expect>,
}

/// The content of the file.
struct Vectors {
    log: [u8; 256],
    exp: [u8; 256],
    inv: [u8; 256],
    mul: [[u8; 256]; 256],
    /// The payload of the digest sample and the digest the Go package computed for it.
    sample: Option<(Vec<u8>, [u8; 32])>,
    records: Vec<Record>,
}

/// Reads the vector file and fails the test with the offset it stopped at, so that a truncated or a
/// damaged file never looks like a coding mistake.
fn read_vectors() -> Vectors {
    let path = format!("{}/{}", env!("CARGO_MANIFEST_DIR"), VECTOR_FILE);
    let data = std::fs::read(&path).unwrap_or_else(|err| {
        panic!("cannot read {path}: {err}\nrun `cargo xtask vectors` to write it")
    });
    match parse(&data) {
        Ok(vectors) => vectors,
        Err(err) => panic!("{path} is not a vector file ({err})\nrerun `cargo xtask vectors`"),
    }
}

/// A reader over the file that names the offset of a failure.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| format!("offset {} asks for {n} bytes", self.pos))?;
        if end > self.data.len() {
            return Err(format!(
                "file ends at {} bytes, the record at offset {} asks for {n}",
                self.data.len(),
                self.pos
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<usize, String> {
        let bytes = self.take(2)?;
        Ok(usize::from(u16::from_le_bytes([bytes[0], bytes[1]])))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// Reads one shard value of a record.
    fn expect_shard(&mut self) -> Result<Expect, String> {
        match self.u8()? {
            0 => {
                let len = self.u32()? as usize;
                if len > INLINE_LIMIT {
                    return Err(format!(
                        "offset {}: a shard of {len} bytes is stored as bytes, above the limit of {INLINE_LIMIT}",
                        self.pos
                    ));
                }
                Ok(Expect::Bytes(self.take(len)?.to_vec()))
            }
            1 => {
                let bytes = self.take(32)?;
                let mut digest = [0u8; 32];
                digest.copy_from_slice(bytes);
                Ok(Expect::Digest(digest))
            }
            other => Err(format!("offset {}: unknown shard tag {other}", self.pos)),
        }
    }
}

fn parse(data: &[u8]) -> Result<Vectors, String> {
    let mut cur = Cursor { data, pos: 0 };
    if cur.take(MAGIC.len())? != MAGIC {
        return Err("the magic does not match".to_string());
    }
    let mut vectors = Vectors {
        log: [0; 256],
        exp: [0; 256],
        inv: [0; 256],
        mul: [[0; 256]; 256],
        sample: None,
        records: Vec::new(),
    };
    while cur.pos < data.len() {
        let tag = cur.u8()?;
        match tag {
            RECORD_TABLE => {
                let kind = cur.u8()?;
                let len = cur.u32()? as usize;
                let bytes = cur.take(len)?;
                match kind {
                    TABLE_LOG | TABLE_EXP | TABLE_INV => {
                        if len != 256 {
                            return Err(format!("table {kind} holds {len} bytes"));
                        }
                        let table = match kind {
                            TABLE_LOG => &mut vectors.log,
                            TABLE_EXP => &mut vectors.exp,
                            _ => &mut vectors.inv,
                        };
                        table.copy_from_slice(bytes);
                    }
                    TABLE_MUL => {
                        if len != 256 * 256 {
                            return Err(format!("the multiply table holds {len} bytes"));
                        }
                        for (row, want) in vectors.mul.iter_mut().zip(bytes.chunks(256)) {
                            row.copy_from_slice(want);
                        }
                    }
                    other => return Err(format!("unknown table kind {other}")),
                }
            }
            RECORD_DIGEST_SAMPLE => {
                let len = cur.u32()? as usize;
                let payload = cur.take(len)?.to_vec();
                let digest = cur.take(32)?;
                let mut value = [0u8; 32];
                value.copy_from_slice(digest);
                vectors.sample = Some((payload, value));
            }
            RECORD_ENCODE | RECORD_RECONSTRUCT => {
                let header = read_header(&mut cur, tag)?;
                let lost = if tag == RECORD_RECONSTRUCT {
                    let count = cur.u16()?;
                    let mut lost = Vec::with_capacity(count);
                    for _ in 0..count {
                        lost.push(cur.u16()?);
                    }
                    lost
                } else {
                    Vec::new()
                };
                let count = if tag == RECORD_RECONSTRUCT {
                    header.data + header.parity
                } else {
                    header.parity
                };
                let mut shards = Vec::with_capacity(count);
                for _ in 0..count {
                    shards.push(cur.expect_shard()?);
                }
                vectors.records.push(Record {
                    header,
                    lost,
                    shards,
                });
            }
            other => {
                return Err(format!(
                    "offset {}: unknown record tag {other}",
                    cur.pos - 1
                ));
            }
        }
    }
    Ok(vectors)
}

fn read_header(cur: &mut Cursor, tag: u8) -> Result<Header, String> {
    Ok(Header {
        tag,
        data: cur.u16()?,
        parity: cur.u16()?,
        size: cur.u32()? as usize,
        matrix: cur.u8()?,
        case: cur.u32()?,
    })
}

/// Reports whether the shards of a record are the expected ones, byte for byte where the file holds
/// the bytes and by digest where it holds a digest.
fn matches(expect: &Expect, got: &[u8]) -> bool {
    match expect {
        Expect::Bytes(want) => want == got,
        Expect::Digest(want) => {
            let digest: [u8; 32] = Sha256::digest(got).into();
            &digest == want
        }
    }
}

/// The first bytes of a shard as hex, so that a failure shows what it compared.
fn preview(bytes: &[u8]) -> String {
    let keep = bytes.len().min(16);
    let mut out = String::new();
    for &b in &bytes[..keep] {
        write!(&mut out, "{b:02x}").expect("writing to a String cannot fail");
    }
    if bytes.len() > keep {
        write!(&mut out, ".. ({} bytes)", bytes.len()).expect("writing to a String cannot fail");
    }
    out
}

/// The preview of every shard of a block, for the message of a failure.
fn preview_many(shards: &[Vec<u8>]) -> String {
    let mut out = String::new();
    for (i, shard) in shards.iter().enumerate() {
        write!(&mut out, "[{i}]={} ", preview(shard)).expect("writing to a String cannot fail");
    }
    out
}

/// The preview of what the file holds for one shard.
fn preview_expect(expect: &Expect) -> String {
    match expect {
        Expect::Bytes(bytes) => preview(bytes),
        Expect::Digest(digest) => {
            let mut out = String::from("digest ");
            for &b in &digest[..8] {
                write!(&mut out, "{b:02x}").expect("writing to a String cannot fail");
            }
            out
        }
    }
}

fn matrix_kind(matrix: u8) -> MatrixKind {
    match matrix {
        MATRIX_DEFAULT => MatrixKind::Vandermonde,
        MATRIX_CAUCHY => MatrixKind::Cauchy,
        other => panic!("unknown matrix kind {other}"),
    }
}

#[test]
fn field_tables_match_the_go_package() {
    let vectors = read_vectors();
    assert_eq!(vectors.log, reedsolomon::gf256::LOG_TABLE, "the log table");
    assert_eq!(vectors.exp, reedsolomon::gf256::EXP_TABLE, "the exp table");
    assert_eq!(
        vectors.inv,
        reedsolomon::gf256::INV_TABLE,
        "the inverse table"
    );
    assert_eq!(
        vectors.mul,
        reedsolomon::gf256::MUL_TABLE,
        "the multiply table"
    );
}

#[test]
fn digest_implementation_matches_the_go_package() {
    let vectors = read_vectors();
    let (payload, want) = vectors.sample.expect("the file holds a digest sample");
    // The digest implementation has to agree with the one that wrote the file, or a digest of a big
    // shard would prove nothing.
    assert_eq!(Sha256::digest(&payload).as_slice(), &want[..]);
}

#[test]
fn encode_matches_the_go_package() {
    let vectors = read_vectors();
    let mut checked = 0;
    for record in vectors
        .records
        .iter()
        .filter(|record| record.header.tag == RECORD_ENCODE)
    {
        let header = record.header;
        let encoder = ReedSolomon::with_kernel(
            header.data,
            header.parity,
            &Options::new().matrix(matrix_kind(header.matrix)),
            Box::new(TableKernel),
        )
        .expect("the shape of a record builds");

        let shards = encoded_block(&encoder, &header);

        for (index, expect) in record.shards.iter().enumerate() {
            let got = &shards[header.data + index];
            assert!(
                matches(expect, got),
                "parity shard {index} of {}x{} size {} case {} matrix {} differs\n  input  {}\n  want   {}\n  got    {}",
                header.data,
                header.parity,
                header.size,
                header.case,
                header.matrix,
                preview_many(&shards[..header.data]),
                preview_expect(expect),
                preview(got),
            );
        }
        checked += 1;
    }
    assert!(checked > 1000, "only {checked} encode records in the file");
    println!("encode: {checked} records compared");
}

#[test]
fn reconstruct_matches_the_go_package() {
    let vectors = read_vectors();
    let mut checked = 0;
    for record in vectors
        .records
        .iter()
        .filter(|record| record.header.tag == RECORD_RECONSTRUCT)
    {
        let header = record.header;
        let encoder = reedsolomon::ReedSolomon::with_kernel(
            header.data,
            header.parity,
            &Options::new().matrix(matrix_kind(header.matrix)),
            Box::new(reedsolomon::TableKernel),
        )
        .expect("the shape of a record builds");
        let total = header.data + header.parity;
        assert_eq!(record.shards.len(), total);
        assert!(!record.lost.is_empty() && record.lost.len() <= header.parity);

        // The parity shards of the block come from this codec, which the encode records already
        // pinned to the Go package.
        let mut shards: Vec<Option<Vec<u8>>> = encoded_block(&encoder, &header)
            .into_iter()
            .map(Some)
            .collect();

        for &index in &record.lost {
            shards[index] = None;
        }
        encoder.reconstruct(&mut shards).unwrap_or_else(|err| {
            panic!(
                "reconstruct {}x{} size {} case {} lost {:?}: {err}",
                header.data, header.parity, header.size, header.case, record.lost
            )
        });

        for (index, expect) in record.shards.iter().enumerate() {
            let got = shards[index].as_ref().unwrap_or_else(|| {
                panic!(
                    "shard {index} stayed missing after a reconstruct of {:?}",
                    record.lost
                )
            });
            assert_eq!(got.len(), header.size, "shard {index} has the wrong length");
            assert!(
                matches(expect, got),
                "shard {index} of {}x{} size {} case {} lost {:?} differs",
                header.data,
                header.parity,
                header.size,
                header.case,
                record.lost,
            );
        }
        checked += 1;
    }
    assert!(
        checked > 1000,
        "only {checked} reconstruct records in the file"
    );
    println!("reconstruct: {checked} records compared");
}

/// The block of a record: the data shards from the generator, then the parity shards that `encoder`
/// computes for them.
fn encoded_block(encoder: &ReedSolomon, header: &Header) -> Vec<Vec<u8>> {
    let mut shards = data_shards(header);
    shards.extend(std::iter::repeat_with(|| vec![0u8; header.size]).take(header.parity));
    let mut views: Vec<&mut [u8]> = shards.iter_mut().map(|s| &mut s[..]).collect();
    encoder.encode(&mut views).unwrap_or_else(|err| {
        panic!(
            "encode {}x{} size {} case {}: {err}",
            header.data, header.parity, header.size, header.case
        )
    });
    shards
}

/// Fills the data shards of a record with the generator, one independent stream per shard. The Go
/// test that wrote the file runs the same arithmetic on the same coordinates, so both languages
/// fill a shard the same way.
fn data_shards(header: &Header) -> Vec<Vec<u8>> {
    (0..header.data)
        .map(|shard| {
            let mut shard_bytes = vec![0u8; header.size];
            let mut rand = Rand {
                state: seed(header, shard),
            };
            rand.fill(&mut shard_bytes);
            shard_bytes
        })
        .collect()
}

/// The 16 label bytes of one shard of one record.
///
/// - The tag of the record type.
/// - The shape, as the data count and the parity count.
/// - The shard size.
/// - The matrix kind.
/// - The case number.
/// - The shard index.
fn seed(header: &Header, shard: usize) -> u64 {
    let mut label = [0u8; 16];
    label[0] = RECORD_ENCODE;
    label[1..3].copy_from_slice(&(header.data as u16).to_le_bytes());
    label[3..5].copy_from_slice(&(header.parity as u16).to_le_bytes());
    label[5..9].copy_from_slice(&(header.size as u32).to_le_bytes());
    label[9] = header.matrix;
    label[10..14].copy_from_slice(&header.case.to_le_bytes());
    label[14..16].copy_from_slice(&(shard as u16).to_le_bytes());
    fnv1a(&label)
}
