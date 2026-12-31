//! A call goes through the shards in rounds, with one buffer per shard, so the shards can be longer than the memory.

use crate::pool::Pool;
use crate::{Error, MAX_SHARDS, Options, ReedSolomon, Shard};
use std::io::{self, Read, Write};
use std::thread::Builder;

const DEFAULT_BLOCK_SIZE: usize = 4 << 20;

/// `None` for a shard that is missing.
type Source<'a> = Option<&'a mut (dyn Read + Send)>;

/// `None` for a shard that nobody wants.
type Sink<'a> = Option<&'a mut (dyn Write + Send)>;

/// Why a call of a [`StreamEncoder`] failed.
#[derive(Debug)]
#[non_exhaustive]
pub enum StreamError {
    /// The arguments do not fit, or the shards cannot be coded.
    Codec(Error),
    /// A reader failed.
    Read {
        /// The index of the reader in its list.
        shard: usize,
        /// The error of the reader.
        source: io::Error,
    },
    /// A writer failed.
    Write {
        /// The index of the writer in its list.
        shard: usize,
        /// The error of the writer.
        source: io::Error,
    },
    /// The reader or the writer of the whole block failed.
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

/// Codes a block whose shards come from readers and go to writers, for example files or connections. Only a part of
/// every shard is in memory at a time; see [`Options::stream_block_size`]. A [`ReedSolomon`] is faster for a block that
/// fits in memory. There is no Leopard codec for streams.
///
/// ```
/// use reed_solomon_mlir::{Options, StreamEncoder};
///
/// let codec = StreamEncoder::new(2, 1, &Options::new()).unwrap();
/// let mut data = [&b"some"[..], &b"data"[..]];
/// let mut parity = [Vec::new()];
/// codec.encode(&mut data, &mut parity).unwrap();
///
/// // The first shard is lost. The call writes it to `rebuilt`.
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
    /// The buffers of finished calls.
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
        // Room for the buffers of one call with their gaps, but not of two.
        let round = codec.total_shards().saturating_mul(block_size);
        Ok(Self {
            codec,
            block_size,
            concurrent_reads: options.concurrent_reads,
            concurrent_writes: options.concurrent_writes,
            buffers: Pool::new(round.saturating_mul(2)),
        })
    }

    /// Reads the data shards and writes the parity shards. All readers must hold the same count of bytes.
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when a list has the wrong length.
    /// - [`Error::NoShardData`] when the readers are empty.
    /// - [`Error::ShardSizeMismatch`] when one reader ends before another. A part of the parity is then
    ///   already written.
    /// - [`StreamError::Read`] and [`StreamError::Write`] when a reader or a writer fails, or when the system
    ///   refuses the thread for it.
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

    /// Reads all shards, the data shards first, and reports whether the parity matches the data. It stops at the first
    /// round that does not match.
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

    /// Reads the shards of `valid` and writes the missing ones to the writers of `fill`. Both lists have one entry per
    /// shard, the data shards first. A shard with `None` in both stays missing.
    ///
    /// The call does not check the shards that it reads. [`StreamEncoder::verify`] does that.
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when a list has the wrong length, or when there are fewer readers than data
    ///   shards.
    /// - [`Error::ReconstructMismatch`] when a shard has a reader and a writer.
    /// - [`Error::SingularMatrix`] when the present shards do not determine the missing ones.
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

    /// Cuts the first `size` bytes of `data` into data shards and writes them. All shards get the same length. Zeros
    /// fill the last one, and also replace what is missing when `data` ends early.
    ///
    /// # Errors
    ///
    /// - [`Error::ShortData`] when `size` is 0.
    /// - [`Error::TooFewShards`] when `dst` does not hold one writer per data shard.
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

    /// Writes the first `out_size` bytes of the block to `dst`. This is the inverse of [`StreamEncoder::split`] and
    /// reads only the data shards.
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when `shards` holds fewer readers than there are data shards.
    /// - [`Error::ShortData`] when the shards hold fewer than `out_size` bytes.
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

    /// The length of the next piece of a copy, with `left` bytes to go.
    fn copy_size(&self, left: u64) -> usize {
        usize::try_from(left).map_or(self.block_size, |left| left.min(self.block_size))
    }

    /// Fills the buffers from `sources`, round by round, and calls `code` with them. The buffers behind those of the
    /// sources are for the output of `code`. It stops when the readers end or when `code` returns `false`, and returns
    /// the last answer of `code`.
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

    /// Fills one buffer per source and returns the bytes per source, or 0 at the end.
    ///
    /// Without threads, it stops at the first reader that fails, and at one that ends at another place than those
    /// before it.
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
            // An error of a reader explains more than the wrong count that comes with it, so it goes first.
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

    /// Writes each buffer to its writer. With threads, all writers get their buffer. Of several failed writers, it
    /// reports the first in the list, so that the answer does not depend on the order of the threads.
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

/// The result of a thread. A panic in it goes on in the caller.
fn joined<T>(thread: std::thread::ScopedJoinHandle<'_, T>) -> T {
    thread
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

/// Reads until `buf` is full or the reader ends.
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
