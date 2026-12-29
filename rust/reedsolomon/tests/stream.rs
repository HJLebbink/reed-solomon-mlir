//! The stream codec against the codec in memory, and its answers to readers and writers that fail.

#[allow(dead_code)] // Every test file uses a part of the shared generator.
mod common;

use common::Rand;
use reedsolomon::{CodecKind, Error, Options, ReedSolomon, StreamEncoder, StreamError};
use std::io::{self, Read, Write};

/// The bytes of a round in these tests.
const BLOCK: usize = 1000;

/// Shard sizes below, at and above one round, and one of several rounds.
const SIZES: [usize; 6] = [1, 999, 1000, 1001, 2000, 5003];

/// The options of a stream codec with small rounds, with and without a thread per shard.
fn each_mode() -> impl Iterator<Item = Options> {
    (0..4).map(|mode| {
        Options::new()
            .stream_block_size(BLOCK)
            .concurrent_stream_reads(mode & 1 != 0)
            .concurrent_stream_writes(mode & 2 != 0)
    })
}

fn encoded(data: usize, parity: usize, size: usize) -> Vec<Vec<u8>> {
    let mut rand = Rand { state: size as u64 };
    let mut shards = vec![vec![0u8; size]; data + parity];
    shards[..data].iter_mut().for_each(|s| rand.fill(s));
    let rs = ReedSolomon::new(data, parity).unwrap();
    let mut views: Vec<&mut [u8]> = shards.iter_mut().map(Vec::as_mut_slice).collect();
    rs.encode(&mut views).unwrap();
    shards
}

/// A reader that gives at most seven bytes at a time, reports an interrupt now and then, and fails with an
/// error at byte `fail_at`.
struct Trickle<'a> {
    bytes: &'a [u8],
    calls: usize,
    fail_at: Option<usize>,
}

impl<'a> Trickle<'a> {
    fn new(bytes: &'a [u8], fail_at: Option<usize>) -> Self {
        Self {
            bytes,
            calls: 0,
            fail_at,
        }
    }
}

impl Read for Trickle<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.calls += 1;
        if self.calls % 5 == 0 {
            return Err(io::ErrorKind::Interrupted.into());
        }
        if self.fail_at == Some(0) {
            return Err(io::Error::other("the disk is gone"));
        }
        let take = buf.len().min(7).min(self.fail_at.unwrap_or(7));
        let count = self.bytes.read(&mut buf[..take])?;
        self.fail_at = self.fail_at.map(|left| left - count);
        Ok(count)
    }
}

/// A writer that takes no byte.
struct Full;

impl Write for Full {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Ok(0)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The streams give the parity, the verdict and the rebuilt shards of the codec in memory.
#[test]
fn streams_code_like_the_codec_in_memory() {
    for (data, parity) in [(1, 1), (4, 2), (12, 4), (3, 0)] {
        for size in SIZES {
            let block = encoded(data, parity, size);
            for options in each_mode() {
                let name = format!("{data}x{parity} size {size} {options:?}");
                let codec = StreamEncoder::new(data, parity, &options).unwrap();
                let readers = || block.iter().map(|shard| Trickle::new(shard, None));

                let mut written = vec![Vec::new(); parity];
                let mut sources: Vec<_> = readers().take(data).collect();
                codec.encode(&mut sources, &mut written).unwrap();
                assert!(written == block[data..], "{name}");

                let mut sources: Vec<_> = readers().collect();
                assert!(codec.verify(&mut sources).unwrap(), "{name}");
                if parity > 0 {
                    let mut broken = block.clone();
                    broken[data][size - 1] ^= 1;
                    let mut sources: Vec<&[u8]> = broken.iter().map(Vec::as_slice).collect();
                    assert!(!codec.verify(&mut sources).unwrap(), "{name}");
                }

                // Every second shard is lost, and the caller wants all of them but the last one.
                let lost: Vec<usize> = (0..data + parity).step_by(2).take(parity).collect();
                let wanted = &lost[..lost.len().saturating_sub(1).max(lost.len().min(1))];
                let mut valid: Vec<_> = readers().map(Some).collect();
                let mut fill: Vec<Option<Vec<u8>>> = vec![None; data + parity];
                lost.iter().for_each(|&index| valid[index] = None);
                wanted
                    .iter()
                    .for_each(|&index| fill[index] = Some(Vec::new()));
                codec.reconstruct(&mut valid, &mut fill).unwrap();
                for &index in wanted {
                    assert!(fill[index].as_ref() == Some(&block[index]), "{name}");
                }
            }
        }
    }
}

/// `split` cuts an object into padded shards, and `join` gives the object back.
#[test]
fn split_and_join_are_inverse() {
    let options = Options::new().stream_block_size(BLOCK);
    let codec = StreamEncoder::new(4, 2, &options).unwrap();
    for size in [1, 4, 3999, 4000, 4001, 20_003] {
        let mut object = vec![0u8; size];
        Rand { state: 9 }.fill(&mut object);
        let mut shards = vec![Vec::new(); 4];
        // The bytes of the reader behind the object belong to the caller.
        let mut source = object.clone();
        source.extend([0xff; 50]);
        codec
            .split(Trickle::new(&source, None), &mut shards, size as u64)
            .unwrap();
        let mut padded = object.clone();
        padded.resize(size.div_ceil(4) * 4, 0);
        assert!(shards.concat() == padded, "{size}");

        let mut readers: Vec<_> = shards.iter().map(|s| Trickle::new(s, None)).collect();
        let mut joined = Vec::new();
        codec.join(&mut joined, &mut readers, size as u64).unwrap();
        assert!(joined == object, "{size}");
        let mut readers: Vec<&[u8]> = shards.iter().map(Vec::as_slice).collect();
        let answer = codec.join(io::sink(), &mut readers, padded.len() as u64 + 1);
        assert!(matches!(answer, Err(StreamError::Codec(Error::ShortData))));
    }
}

/// A call names the shard whose reader or writer failed.
#[test]
fn a_failure_names_its_shard() {
    let block = encoded(4, 2, 2500);
    for options in each_mode() {
        let codec = StreamEncoder::new(4, 2, &options).unwrap();
        let sources = |failing: usize| -> Vec<Trickle> {
            let reader = |(index, shard)| Trickle::new(shard, (index == failing).then_some(1500));
            block
                .iter()
                .map(Vec::as_slice)
                .enumerate()
                .map(reader)
                .collect()
        };
        let answer = codec.verify(&mut sources(3));
        assert!(
            matches!(answer, Err(StreamError::Read { shard: 3, .. })),
            "{answer:?}"
        );

        let mut sinks: Vec<Box<dyn Write + Send>> = vec![Box::new(Vec::new()), Box::new(Full)];
        let answer = codec.encode(&mut sources(9)[..4], &mut sinks);
        assert!(
            matches!(answer, Err(StreamError::Write { shard: 1, .. })),
            "{answer:?}"
        );

        let mut valid: Vec<Option<Trickle>> = sources(9).into_iter().map(Some).collect();
        let mut fill = [None, None, None, Some(Full), None, None];
        valid[3] = None;
        let answer = codec.reconstruct(&mut valid, &mut fill);
        assert!(
            matches!(answer, Err(StreamError::Write { shard: 3, .. })),
            "{answer:?}"
        );
    }
}

/// The error of the codec that a stream call answered.
fn refusal<T: std::fmt::Debug>(answer: Result<T, StreamError>) -> Error {
    match answer {
        Err(StreamError::Codec(error)) => error,
        answer => panic!("{answer:?} is no refusal of the codec"),
    }
}

/// A call refuses lists that do not fit the shape, and shards of different lengths.
#[test]
fn streams_report_shards_that_do_not_fit() {
    let block = encoded(4, 2, 2000);
    for options in each_mode() {
        let codec = StreamEncoder::new(4, 2, &options).unwrap();
        let sources = || -> Vec<&[u8]> { block.iter().map(Vec::as_slice).collect() };
        assert_eq!(
            refusal(codec.verify(&mut sources()[..5])),
            Error::TooFewShards
        );
        let mut empty: Vec<&[u8]> = vec![&[]; 6];
        assert_eq!(refusal(codec.verify(&mut empty)), Error::NoShardData);
        // One reader ends inside a round, and one ends where a round does.
        for len in [1999, 1000, 0] {
            for index in [0, 2, 5] {
                let mut sources = sources();
                sources[index] = &sources[index][..len];
                assert_eq!(
                    refusal(codec.verify(&mut sources)),
                    Error::ShardSizeMismatch
                );
            }
        }

        let some = |indices: &[usize]| -> Vec<Option<&[u8]>> {
            let source = |index| indices.contains(&index).then(|| &block[index][..]);
            (0..6).map(source).collect()
        };
        let fill = |index: usize| -> Vec<Option<Vec<u8>>> {
            (0..6)
                .map(|other| (other == index).then(Vec::new))
                .collect()
        };
        let rebuild =
            |valid: &[usize], index| codec.reconstruct(&mut some(valid), &mut fill(index));
        assert_eq!(
            refusal(rebuild(&[0, 1, 2, 3], 0)),
            Error::ReconstructMismatch
        );
        assert_eq!(refusal(rebuild(&[1, 2, 3], 0)), Error::TooFewShards);
        assert_eq!(refusal(rebuild(&[], 0)), Error::NoShardData);
    }
    let codec = StreamEncoder::new(4, 2, &Options::new()).unwrap();
    let mut sinks = vec![Vec::new(); 4];
    assert_eq!(
        refusal(codec.split(io::empty(), &mut sinks, 0)),
        Error::ShortData
    );
    assert_eq!(
        refusal(codec.split(io::empty(), &mut sinks[..3], 9)),
        Error::TooFewShards
    );

    let leopard = Options::new().codec(CodecKind::Leopard);
    assert_eq!(
        StreamEncoder::new(200, 57, &leopard).err(),
        Some(Error::TooManyShards)
    );
}
