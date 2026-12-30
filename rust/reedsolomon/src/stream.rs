//! The codec for shards that stand behind readers and writers.
//!
//! A call moves the shards of a block through memory in rounds of one buffer per shard. The buffers of a
//! round hold [`Options::stream_block_size`] bytes each, so the shards themselves can be of any length.

use crate::pool::Pool;
use crate::{Error, MAX_SHARDS, Options, ReedSolomon, Shard};
use std::io::{self, Read, Write};
use std::thread::Builder;

/// The bytes of every shard in one round where the options name no other count.
const DEFAULT_BLOCK_SIZE: usize = 4 << 20;

/// A reader of one shard, or `None` for a shard that the caller lost.
type Source<'a> = Option<&'a mut (dyn Read + Send)>;

/// A writer of one shard, or `None` for a shard that the caller does not want.
type Sink<'a> = Option<&'a mut (dyn Write + Send)>;

/// What went wrong in a call of a [`StreamEncoder`].
#[derive(Debug)]
#[non_exhaustive]
pub enum StreamError {
    /// The codec refused the call.
    Codec(Error),
    /// The reader of a shard failed.
    Read {
        /// The place of the shard in the list of readers.
        shard: usize,
        /// The error of the reader.
        source: io::Error,
    },
    /// The writer of a shard failed.
    Write {
        /// The place of the shard in the list of writers.
        shard: usize,
        /// The error of the writer.
        source: io::Error,
    },
    /// The reader or the writer of the whole object failed.
    Object(io::Error),
}

impl std::fmt::Display for StreamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StreamError::Codec(error) => error.fmt(f),
            StreamError::Read { shard, source } => write!(f, "reading shard {shard}: {source}"),
            StreamError::Write { shard, source } => write!(f, "writing shard {shard}: {source}"),
            StreamError::Object(source) => write!(f, "copying the object: {source}"),
        }
    }
}

impl std::error::Error for StreamError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            StreamError::Codec(error) => Some(error),
            StreamError::Read { source, .. }
            | StreamError::Write { source, .. }
            | StreamError::Object(source) => Some(source),
        }
    }
}

impl From<Error> for StreamError {
    fn from(error: Error) -> Self {
        StreamError::Codec(error)
    }
}

/// The encoder and decoder of one shape for shards behind readers and writers.
///
/// Use it when the shards of a block do not fit in memory together. [`ReedSolomon`] is faster where they
/// do. The Leopard codecs have no stream form.
///
/// An encoder keeps the buffers of one round between its calls, which is [`Options::stream_block_size`] bytes per
/// shard.
///
/// ```
/// use reedsolomon::{Options, StreamEncoder};
///
/// let codec = StreamEncoder::new(2, 1, &Options::new()).unwrap();
/// let mut data = [&b"some"[..], &b"data"[..]];
/// let mut parity = [Vec::new()];
/// codec.encode(&mut data, &mut parity).unwrap();
///
/// // The reader of the first shard is lost, so the call writes that shard.
/// let mut valid = [None, Some(&b"data"[..]), Some(&parity[0][..])];
/// let mut rebuilt = Vec::new();
/// codec.reconstruct(&mut valid, &mut [Some(&mut rebuilt), None, None]).unwrap();
/// assert_eq!(rebuilt, b"some");
/// ```
#[derive(Debug)]
pub struct StreamEncoder {
    codec: ReedSolomon,
    block_size: usize,
    concurrent_reads: bool,
    concurrent_writes: bool,
    /// The buffers of one round, which a finished call keeps for the next one.
    buffers: Pool,
}

impl StreamEncoder {
    /// Builds the stream codec of a shape.
    ///
    /// # Errors
    ///
    /// - [`Error::TooManyShards`] when the two counts pass [`MAX_SHARDS`] together.
    /// - [`Error::NotSupported`] when the options ask for a Leopard codec.
    /// - The other errors of [`ReedSolomon::with_options`].
    pub fn new(data_shards: usize, parity_shards: usize, options: &Options) -> Result<Self, Error> {
        if data_shards.saturating_add(parity_shards) > MAX_SHARDS {
            return Err(Error::TooManyShards);
        }
        let codec = ReedSolomon::with_options(data_shards, parity_shards, options)?;
        if codec.matrix_row(0).is_none() {
            return Err(Error::NotSupported);
        }
        let block_size = match options.stream_block_size {
            0 => DEFAULT_BLOCK_SIZE,
            bytes => bytes,
        };
        // The bound has room for the shards of one round and the gaps between them, and not for a second round.
        let round = codec.total_shards().saturating_mul(block_size);
        Ok(Self {
            codec,
            block_size,
            concurrent_reads: options.concurrent_reads,
            concurrent_writes: options.concurrent_writes,
            buffers: Pool::new(round.saturating_mul(2)),
        })
    }

    /// Reads the data shards from `data` and writes the parity shards to `parity`. Every reader has to
    /// hold as many bytes as the first one, and every writer takes that count.
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when the lists do not hold exactly the shards of the shape.
    /// - [`Error::NoShardData`] when no reader holds a byte.
    /// - [`Error::ShardSizeMismatch`] when the readers hold different counts. The writers may have taken
    ///   the rounds before that.
    /// - [`StreamError::Read`] and [`StreamError::Write`] when a reader or a writer fails, or when the system
    ///   refuses the thread that [`Options::concurrent_stream_reads`] or
    ///   [`Options::concurrent_stream_writes`] gives it.
    pub fn encode<R: Read + Send, W: Write + Send>(
        &self,
        data: &mut [R],
        parity: &mut [W],
    ) -> Result<(), StreamError> {
        let data_shards = self.codec.data_shards();
        if data.len() != data_shards || parity.len() != self.codec.parity_shards() {
            return Err(Error::TooFewShards.into());
        }
        let mut sources: Vec<Source> = data.iter_mut().map(|r| Some(r as _)).collect();
        let mut sinks: Vec<Sink> = parity.iter_mut().map(|w| Some(w as _)).collect();
        self.rounds(&mut sources, |shards| {
            self.codec.encode(shards)?;
            self.write(&mut sinks, &shards[data_shards..])?;
            Ok(true)
        })?;
        Ok(())
    }

    /// Reports whether the parity shards that `shards` holds are the parity of its data shards. The list
    /// holds a reader per shard, the data shards first. The call stops reading at the first round that
    /// does not match.
    ///
    /// # Errors
    ///
    /// The errors of [`StreamEncoder::encode`] for its readers.
    pub fn verify<R: Read + Send>(&self, shards: &mut [R]) -> Result<bool, StreamError> {
        if shards.len() != self.codec.total_shards() {
            return Err(Error::TooFewShards.into());
        }
        let mut sources: Vec<Source> = shards.iter_mut().map(|r| Some(r as _)).collect();
        self.rounds(&mut sources, |shards| {
            let shards: Vec<&[u8]> = shards.iter().map(|shard| &**shard).collect();
            Ok(self.codec.verify(&shards)?)
        })
    }

    /// Reads the shards that `valid` holds and writes the missing ones that `fill` asks for. Both lists
    /// hold one entry per shard of the shape, the data shards first. The call does not check the shards it
    /// reads. [`StreamEncoder::verify`] does that.
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when a list does not hold exactly the shards of the shape, or when fewer
    ///   readers are present than there are data shards.
    /// - [`Error::ReconstructMismatch`] when a shard has both a reader and a writer.
    /// - [`Error::SingularMatrix`] when the shards that are present cannot produce the missing ones.
    /// - The errors of [`StreamEncoder::encode`] for its readers and writers.
    pub fn reconstruct<R: Read + Send, W: Write + Send>(
        &self,
        valid: &mut [Option<R>],
        fill: &mut [Option<W>],
    ) -> Result<(), StreamError> {
        let total = self.codec.total_shards();
        if valid.len() != total || fill.len() != total {
            return Err(Error::TooFewShards.into());
        }
        let both = |(source, sink): (&Option<R>, &Option<W>)| source.is_some() && sink.is_some();
        if valid.iter().zip(fill.iter()).any(both) {
            return Err(Error::ReconstructMismatch.into());
        }
        let is_wanted: Vec<bool> = fill.iter().map(Option::is_some).collect();
        let is_present: Vec<bool> = valid.iter().map(Option::is_some).collect();
        if is_present.iter().filter(|&&present| present).count() < self.codec.data_shards() {
            return Err(Error::TooFewShards.into());
        }
        let mut sources: Vec<Source> = Vec::with_capacity(total);
        for reader in valid.iter_mut() {
            sources.push(reader.as_mut().map(|reader| reader as _));
        }
        let mut sinks: Vec<Sink> = Vec::with_capacity(total);
        for writer in fill.iter_mut() {
            sinks.push(writer.as_mut().map(|writer| writer as _));
        }
        self.rounds(&mut sources, |shards| {
            let mut list: Vec<Shard> = Vec::with_capacity(total);
            for (index, shard) in shards.iter_mut().enumerate() {
                list.push(if is_present[index] {
                    Shard::Present(shard)
                } else if is_wanted[index] {
                    Shard::Wanted(shard)
                } else {
                    Shard::Lost
                });
            }
            self.codec.rebuild(&mut list)?;
            self.write(&mut sinks, shards)?;
            Ok(true)
        })?;
        Ok(())
    }

    /// Cuts the first `size` bytes of the object that `data` holds into data shards and writes one to each
    /// writer of `dst`. A shard holds `size` divided by the data shards, rounded up. Zeros follow the last
    /// byte of the object, also where `data` ends before `size`.
    ///
    /// # Errors
    ///
    /// - [`Error::ShortData`] when `size` is 0.
    /// - [`Error::TooFewShards`] when `dst` does not hold exactly the data shards.
    /// - [`StreamError::Object`] when `data` fails, and [`StreamError::Write`] when a writer fails.
    pub fn split<W: Write>(
        &self,
        data: impl Read,
        dst: &mut [W],
        size: u64,
    ) -> Result<(), StreamError> {
        if size == 0 {
            return Err(Error::ShortData.into());
        }
        if dst.len() != self.codec.data_shards() {
            return Err(Error::TooFewShards.into());
        }
        let per_shard = size.div_ceil(dst.len() as u64);
        let mut object = data.take(size).chain(io::repeat(0));
        let mut buf = vec![0u8; self.copy_size(per_shard)];
        for (shard, sink) in dst.iter_mut().enumerate() {
            let mut left = per_shard;
            while left > 0 {
                let part = &mut buf[..self.copy_size(left)];
                object.read_exact(part).map_err(StreamError::Object)?;
                sink.write_all(part)
                    .map_err(|source| StreamError::Write { shard, source })?;
                left -= part.len() as u64;
            }
        }
        Ok(())
    }

    /// Writes the first `out_size` bytes of the object that the data shards of `shards` hold to `dst`. This
    /// is the inverse of [`StreamEncoder::split`]. The call reads no parity shard.
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when `shards` holds fewer than the data shards of the shape.
    /// - [`Error::ShortData`] when the data shards together hold fewer bytes than `out_size`.
    /// - [`StreamError::Read`] when a reader fails, and [`StreamError::Object`] when `dst` fails.
    pub fn join<R: Read>(
        &self,
        mut dst: impl Write,
        shards: &mut [R],
        out_size: u64,
    ) -> Result<(), StreamError> {
        let data_shards = self.codec.data_shards();
        if shards.len() < data_shards {
            return Err(Error::TooFewShards.into());
        }
        let mut left = out_size;
        let mut buf = vec![0u8; self.copy_size(left)];
        for (shard, reader) in shards[..data_shards].iter_mut().enumerate() {
            while left > 0 {
                let part = &mut buf[..self.copy_size(left)];
                let count = read_full(reader, part)
                    .map_err(|source| StreamError::Read { shard, source })?;
                dst.write_all(&part[..count]).map_err(StreamError::Object)?;
                left -= count as u64;
                if count < part.len() {
                    break;
                }
            }
        }
        if left > 0 {
            return Err(Error::ShortData.into());
        }
        Ok(())
    }

    /// The bytes that one step of a copy moves, with `left` bytes to go.
    fn copy_size(&self, left: u64) -> usize {
        usize::try_from(left).map_or(self.block_size, |left| left.min(self.block_size))
    }

    /// Fills the buffers of one round after the other from `sources` and hands each round to `code`, with
    /// one shard of the bytes that the readers gave per shard of the shape. The sources stand for the first
    /// shards of the shape. The call ends with the readers, or when `code` answers `false`, and returns the
    /// last answer of `code`.
    fn rounds(
        &self,
        sources: &mut [Source],
        mut code: impl FnMut(&mut [&mut [u8]]) -> Result<bool, StreamError>,
    ) -> Result<bool, StreamError> {
        let total = self.codec.total_shards();
        let mut buffers = self.buffers.take(total, self.block_size);
        let mut answer = None;
        while answer != Some(false) {
            let size = self.read(sources, &mut buffers.shards_mut())?;
            if size == 0 {
                break;
            }
            let mut shards: Vec<&mut [u8]> = buffers.heads_mut(size).collect();
            answer = Some(code(&mut shards)?);
        }
        self.buffers.put(buffers);
        answer.ok_or(Error::NoShardData.into())
    }

    /// Fills one buffer per source and returns the count of bytes that every source gave, which is 0 at
    /// the end of the readers.
    ///
    /// The reads of one thread stop at the first reader that fails or that ends on another count than a
    /// reader before it. The readers behind it are not called.
    fn read(&self, sources: &mut [Source], shards: &mut [&mut [u8]]) -> Result<usize, StreamError> {
        let pairs = sources.iter_mut().zip(shards).enumerate();
        let pairs = pairs.filter_map(|(shard, (source, buf))| Some((shard, source.as_mut()?, buf)));
        let mut size = None;
        let mut check = |shard: usize, answer: io::Result<usize>| -> Result<(), StreamError> {
            let count = answer.map_err(|source| StreamError::Read { shard, source })?;
            if *size.get_or_insert(count) != count {
                return Err(Error::ShardSizeMismatch.into());
            }
            Ok(())
        };
        if self.concurrent_reads {
            let answers: Vec<(usize, io::Result<usize>)> = std::thread::scope(|scope| {
                let threads: Vec<_> = pairs
                    .map(|(shard, source, buf)| {
                        let read = move || read_full(source, buf);
                        (shard, Builder::new().spawn_scoped(scope, read))
                    })
                    .collect();
                threads
                    .into_iter()
                    .map(|(shard, thread)| (shard, thread.and_then(joined)))
                    .collect()
            });
            // A reader that failed is the answer of the round, before a count that does not match.
            let (failed, ended): (Vec<_>, Vec<_>) =
                answers.into_iter().partition(|(_, answer)| answer.is_err());
            for (shard, answer) in failed.into_iter().chain(ended) {
                check(shard, answer)?;
            }
        } else {
            for (shard, source, buf) in pairs {
                check(shard, read_full(source, buf))?;
            }
        }
        Ok(size.unwrap_or(0))
    }

    /// Hands every shard to its writer. With one thread per shard, every writer gets its shard even where
    /// another one fails, and the failed writer with the lowest index is the answer.
    fn write(&self, sinks: &mut [Sink], shards: &[&mut [u8]]) -> Result<(), StreamError> {
        let pairs = sinks.iter_mut().zip(shards).enumerate();
        let pairs = pairs.filter_map(|(shard, (sink, buf))| Some((shard, sink.as_mut()?, buf)));
        if !self.concurrent_writes {
            for (shard, sink, buf) in pairs {
                sink.write_all(buf)
                    .map_err(|source| StreamError::Write { shard, source })?;
            }
            return Ok(());
        }
        std::thread::scope(|scope| {
            let threads: Vec<_> = pairs
                .map(|(shard, sink, buf)| {
                    let write = move || sink.write_all(buf);
                    (shard, Builder::new().spawn_scoped(scope, write))
                })
                .collect();
            let mut answer = Ok(());
            for (shard, thread) in threads {
                let written = thread.and_then(joined);
                answer = answer.and(written.map_err(|source| StreamError::Write { shard, source }));
            }
            answer
        })
    }
}

/// What a thread returned. A panic of a reader or a writer goes on in the thread of the caller.
fn joined<T>(thread: std::thread::ScopedJoinHandle<'_, T>) -> T {
    thread
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

/// Reads until `buf` is full or the reader ends, and returns the count of bytes.
fn read_full(reader: &mut (impl Read + ?Sized), buf: &mut [u8]) -> io::Result<usize> {
    let mut count = 0;
    while count < buf.len() {
        match reader.read(&mut buf[count..]) {
            Ok(0) => break,
            Ok(read) => count += read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(count)
}
