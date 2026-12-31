//! The matrix codec, and the public type that calls it or a Leopard codec.

use crate::cache::{Cache, Pattern, pattern};
use crate::layout::{AlignedShards, Layout};
use crate::leopard::{Leopard, UNIT};
use crate::matrix::{Matrix, coding_matrix, invert, multiply_row_with_matrix};
use crate::pool::Pool;
use crate::shard::{Shard, fill_lost};
use crate::{CodecKind, Error, Kernel, MAX_SHARDS, Options};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::Builder;

/// Codes blocks of one shape, which is a count of data shards and a count of parity shards.
///
/// Build one value per shape and keep it, because building takes longer than coding a small block. Several threads can
/// use it at the same time.
///
/// A codec keeps the scratch memory of finished calls for the next ones, up to 64 MiB.
#[derive(Debug)]
pub struct ReedSolomon {
    data_shards: usize,
    parity_shards: usize,
    spaced_shards: bool,
    codec: Codec,
    pool: Pool,
}

const MAX_POOL: usize = 64 << 20;

#[derive(Debug)]
enum Codec {
    Matrix(MatrixCodec),
    Leopard8(Leopard<u8>),
    Leopard16(Leopard<u16>),
}

#[derive(Debug)]
struct MatrixCodec {
    data_shards: usize,
    /// The coding matrix row by row. A row has `data_shards` bytes.
    matrix: Vec<u8>,
    kernel: Box<dyn Kernel>,
    /// `None` when the caller turned the cache off.
    inverses: Option<Cache<Pattern, Matrix>>,
    max_threads: usize,
    /// 0 stands for the rule of [`THREAD_BLOCK`].
    min_split_size: usize,
}

/// The least count of bytes of a block, over all its shards, per thread. On an Intel Core i9-11900K with Linux,
/// starting and joining one thread takes as long as coding 1.6 MiB, and the threads also share the memory bandwidth.
const THREAD_BLOCK: usize = 4 << 20;

/// A multiple of the pass of every kernel, so that only the last thread has a rest to code.
const THREAD_UNIT: usize = 4096;

impl ReedSolomon {
    /// Builds the codec of a shape with the default options.
    ///
    /// # Errors
    ///
    /// The errors of [`ReedSolomon::with_options`].
    pub fn new(data_shards: usize, parity_shards: usize) -> Result<Self, Error> {
        Self::with_options(data_shards, parity_shards, &Options::new())
    }

    /// Builds the codec of a shape with the choices of `options`.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidShardCount`] when `data_shards` is 0, or when a shape of more than
    ///   [`MAX_SHARDS`] shards has no parity shard.
    /// - [`Error::TooManyShards`] when the two counts pass 65536 together.
    /// - [`Error::UnsupportedShape`] when a Leopard codec cannot code the two counts.
    /// - [`Error::CustomMatrixTooSmall`] when the rows of [`Options::custom_matrix`] do not fit the shape.
    /// - [`Error::SingularMatrix`] when the coding matrix of the shape cannot be built.
    pub fn with_options(
        data_shards: usize,
        parity_shards: usize,
        options: &Options,
    ) -> Result<Self, Error> {
        let total = check_counts(data_shards, parity_shards)?;
        let is_matrix = parity_shards == 0 || options.codec == CodecKind::Auto;
        if is_matrix && total <= MAX_SHARDS {
            return Self::with_kernel(data_shards, parity_shards, options, options.kernel());
        }
        let codec = match options.codec {
            CodecKind::Leopard if total <= MAX_SHARDS => {
                Codec::Leopard8(Leopard::new(data_shards, parity_shards, options)?)
            }
            _ => Codec::Leopard16(Leopard::new(data_shards, parity_shards, options)?),
        };
        Ok(Self {
            data_shards,
            parity_shards,
            spaced_shards: options.spaced_shards,
            codec,
            pool: Pool::new(MAX_POOL),
        })
    }

    /// Builds the matrix codec of a shape that runs `kernel`, whatever the CPU has. The options choose
    /// everything but the kernel and the codec.
    ///
    /// # Errors
    ///
    /// The errors of [`ReedSolomon::with_options`], and [`Error::TooManyShards`] when the two counts pass
    /// [`MAX_SHARDS`] together.
    pub fn with_kernel(
        data_shards: usize,
        parity_shards: usize,
        options: &Options,
        kernel: Box<dyn Kernel>,
    ) -> Result<Self, Error> {
        let total = check_counts(data_shards, parity_shards)?;
        if total > MAX_SHARDS {
            return Err(Error::TooManyShards);
        }
        Ok(Self {
            data_shards,
            parity_shards,
            spaced_shards: options.spaced_shards,
            codec: Codec::Matrix(MatrixCodec {
                data_shards,
                matrix: coding_matrix(options, data_shards, total)?.concat(),
                kernel,
                inverses: options.inversion_cache.then(Cache::default),
                max_threads: options.max_threads,
                min_split_size: options.min_split_size,
            }),
            pool: Pool::new(MAX_POOL),
        })
    }

    /// The count of data shards.
    pub fn data_shards(&self) -> usize {
        self.data_shards
    }

    /// The count of parity shards.
    pub fn parity_shards(&self) -> usize {
        self.parity_shards
    }

    /// The count of data shards and parity shards together.
    pub fn total_shards(&self) -> usize {
        self.data_shards + self.parity_shards
    }

    /// The number that the length of a shard must be a multiple of: 64 for a Leopard codec, and 1 for the matrix codec.
    pub fn shard_size_multiple(&self) -> usize {
        match self.codec {
            Codec::Matrix(_) => 1,
            Codec::Leopard8(_) | Codec::Leopard16(_) => UNIT,
        }
    }

    /// The row of the coding matrix that computes shard `index`, or `None` for a Leopard codec.
    ///
    /// # Panics
    ///
    /// When the shape has no shard `index`.
    pub fn matrix_row(&self, index: usize) -> Option<&[u8]> {
        assert!(
            index < self.total_shards(),
            "the shape has no shard {index}"
        );
        self.matrix_codec().ok().map(|codec| codec.row(index))
    }

    /// The name of the code that the codec runs, for logs and benchmarks.
    pub fn kernel_name(&self) -> &'static str {
        match &self.codec {
            Codec::Matrix(codec) => codec.kernel.name(),
            Codec::Leopard8(_) => "leopard8",
            Codec::Leopard16(_) => "leopard16",
        }
    }

    /// The matrix codec, or [`Error::NotSupported`] for a call that the Leopard codecs lack.
    fn matrix_codec(&self) -> Result<&MatrixCodec, Error> {
        match &self.codec {
            Codec::Matrix(codec) => Ok(codec),
            Codec::Leopard8(_) | Codec::Leopard16(_) => Err(Error::NotSupported),
        }
    }

    /// Computes the parity shards and writes them over the last shards of the list. `shards` holds the data shards and
    /// then the parity shards, all of one length. The call only reads the data shards.
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when the list has another length than the shape.
    /// - [`Error::NoShardData`] when every shard is empty.
    /// - [`Error::ShardSizeMismatch`] when two shards differ in length.
    /// - [`Error::InvalidShardSize`] when that length is not a multiple of
    ///   [`ReedSolomon::shard_size_multiple`].
    pub fn encode(&self, shards: &mut [&mut [u8]]) -> Result<(), Error> {
        self.check_block(shards)?;
        let (data, parity) = shards.split_at_mut(self.data_shards);
        let data: Vec<&[u8]> = data.iter().map(|shard| &shard[..]).collect();
        self.encode_parity(&data, parity);
        Ok(())
    }

    /// `data` and `parity` belong to a block that [`ReedSolomon::check_block`] accepted.
    fn encode_parity(&self, data: &[&[u8]], parity: &mut [&mut [u8]]) {
        if parity.is_empty() {
            return;
        }
        match &self.codec {
            Codec::Matrix(codec) => codec.code(codec.parity_coefs(), data, parity, true),
            Codec::Leopard8(codec) => codec.encode(data, parity, &self.pool),
            Codec::Leopard16(codec) => codec.encode(data, parity, &self.pool),
        }
    }

    /// Adds the share of one data shard to the parity shards. `index` is the index of `data_shard`. Without parity shards
    /// the call does nothing.
    ///
    /// The parity is complete after one call per data shard, in any order. The caller zeros the parity shards before
    /// the first call. The call cannot notice a data shard that comes twice or never.
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when `parity` does not hold exactly the parity shards.
    /// - [`Error::InvalidShardCount`] when the shape has no data shard `index`.
    /// - [`Error::NoShardData`] when every parity shard is empty.
    /// - [`Error::ShardSizeMismatch`] when two shards differ in length.
    /// - [`Error::NotSupported`] for a Leopard codec.
    pub fn encode_idx(
        &self,
        data_shard: &[u8],
        index: usize,
        parity: &mut [&mut [u8]],
    ) -> Result<(), Error> {
        let codec = self.matrix_codec()?;
        if parity.len() != self.parity_shards {
            return Err(Error::TooFewShards);
        }
        if parity.is_empty() {
            return Ok(());
        }
        if index >= self.data_shards {
            return Err(Error::InvalidShardCount);
        }
        if check_shards(parity)? != data_shard.len() {
            return Err(Error::ShardSizeMismatch);
        }
        codec.code(
            &codec.parity_columns(&[index]),
            &[data_shard],
            parity,
            false,
        );
        Ok(())
    }

    /// Brings `parity` up to date after some data shards changed, without reading the others. `old_data` and `new_data`
    /// have one entry per data shard. A shard that did not change is empty in `new_data`, and its entry in `old_data`
    /// does not matter.
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when a list has another length than the shape asks for.
    /// - [`Error::NoShardData`] when all of `parity` or all of `new_data` is empty.
    /// - [`Error::ShardSizeMismatch`] when two shards that the call uses differ in length.
    /// - [`Error::InvalidInput`] when the old version of a changed shard is empty.
    /// - [`Error::NotSupported`] for a Leopard codec.
    pub fn update(
        &self,
        old_data: &[&[u8]],
        new_data: &[&[u8]],
        parity: &mut [&mut [u8]],
    ) -> Result<(), Error> {
        let codec = self.matrix_codec()?;
        if old_data.len() != self.data_shards
            || new_data.len() != self.data_shards
            || parity.len() != self.parity_shards
        {
            return Err(Error::TooFewShards);
        }
        if new_data.iter().all(|shard| shard.is_empty()) {
            return Err(Error::NoShardData);
        }
        // Without parity shards there is nothing to update, but wrong lists are still an error.
        let size = match parity.is_empty() {
            true => new_data.iter().map(|shard| shard.len()).max().unwrap_or(0),
            false => check_shards(parity)?,
        };
        // Adding is the XOR, so adding the share of the old version again takes it out.
        let mut columns = Vec::new();
        let mut inputs = Vec::new();
        for (index, (&old, &new)) in old_data.iter().zip(new_data).enumerate() {
            if new.is_empty() {
                continue;
            }
            if old.is_empty() {
                return Err(Error::InvalidInput);
            }
            if new.len() != size || old.len() != size {
                return Err(Error::ShardSizeMismatch);
            }
            columns.extend([index, index]);
            inputs.extend([old, new]);
        }
        if !parity.is_empty() {
            codec.code(&codec.parity_columns(&columns), &inputs, parity, false);
        }
        Ok(())
    }

    /// Reports whether the parity shards match the data shards.
    ///
    /// # Errors
    ///
    /// The errors of [`ReedSolomon::encode`].
    pub fn verify(&self, shards: &[&[u8]]) -> Result<bool, Error> {
        let size = self.check_block(shards)?;
        let (data, parity) = shards.split_at(self.data_shards);
        let mut computed = self.pool.take(parity.len(), size);
        self.encode_parity(data, &mut computed.shards_mut());
        let is_equal = computed.shards() == parity;
        self.pool.put(computed);
        Ok(is_equal)
    }

    /// Rebuilds every missing shard, which is `None` or an empty `Vec`. A `Vec` with the capacity for a shard keeps its
    /// memory. `shards` holds the data shards and then the parity shards.
    ///
    /// The call does not check the shards that are present. [`ReedSolomon::verify`] does that afterwards.
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when the list has another length than the shape, or when fewer shards are
    ///   present than there are data shards.
    /// - [`Error::NoShardData`] when every shard is empty.
    /// - [`Error::ShardSizeMismatch`] when two present shards differ in length.
    /// - [`Error::InvalidShardSize`] when that length is not a multiple of
    ///   [`ReedSolomon::shard_size_multiple`].
    /// - [`Error::SingularMatrix`] when the present shards do not determine the missing ones. That can happen
    ///   with [`MatrixKind::Par1`](crate::MatrixKind::Par1) and with [`Options::custom_matrix`].
    pub fn reconstruct(&self, shards: &mut [Option<Vec<u8>>]) -> Result<(), Error> {
        fill_lost(shards, |_| true, |list| self.rebuild(list))
    }

    /// Rebuilds the missing data shards and leaves missing parity shards empty.
    ///
    /// # Errors
    ///
    /// The errors of [`ReedSolomon::reconstruct`].
    pub fn reconstruct_data(&self, shards: &mut [Option<Vec<u8>>]) -> Result<(), Error> {
        let is_data = |index| index < self.data_shards;
        fill_lost(shards, is_data, |list| self.rebuild(list))
    }

    /// Rebuilds the missing shards that `required` marks and leaves the others empty. `required` has one entry per
    /// shard, or one entry per data shard to leave out the parity.
    ///
    /// # Errors
    ///
    /// The errors of [`ReedSolomon::reconstruct`], and [`Error::InvalidInput`] when `required` has another length.
    pub fn reconstruct_some(
        &self,
        shards: &mut [Option<Vec<u8>>],
        required: &[bool],
    ) -> Result<(), Error> {
        if required.len() != self.data_shards && required.len() != self.total_shards() {
            return Err(Error::InvalidInput);
        }
        let is_required = |index| required.get(index) == Some(&true);
        fill_lost(shards, is_required, |list| self.rebuild(list))
    }

    /// Rebuilds the [`Shard::Wanted`] shards from the [`Shard::Present`] ones, in buffers of the caller. `shards` holds
    /// the data shards and then the parity shards.
    ///
    /// This is the fastest rebuild when every buffer starts on a cache line, as those of [`ReedSolomon::alloc_aligned`]
    /// do.
    ///
    /// ```
    /// use reed_solomon_mlir::{ReedSolomon, Shard};
    ///
    /// let rs = ReedSolomon::new(2, 1).unwrap();
    /// let (mut first, second, mut parity) = (*b"some", *b"data", [0; 4]);
    /// rs.encode(&mut [&mut first, &mut second.clone(), &mut parity]).unwrap();
    ///
    /// let mut rebuilt = [0; 4];
    /// let mut shards = [Shard::Wanted(&mut rebuilt), Shard::Present(&second), Shard::Present(&parity)];
    /// rs.rebuild(&mut shards).unwrap();
    /// assert_eq!(&rebuilt, b"some");
    /// ```
    ///
    /// # Errors
    ///
    /// The errors of [`ReedSolomon::reconstruct`]. A call that fails writes to no buffer.
    pub fn rebuild(&self, shards: &mut [Shard]) -> Result<(), Error> {
        if shards.len() != self.total_shards() {
            return Err(Error::TooFewShards);
        }
        let mut sizes = shards.iter().filter_map(Shard::size);
        let size = sizes
            .next()
            .filter(|&size| size != 0)
            .ok_or(Error::NoShardData)?;
        if sizes.any(|other| other != size) {
            return Err(Error::ShardSizeMismatch);
        }
        if size % self.shard_size_multiple() != 0 {
            return Err(Error::InvalidShardSize);
        }
        if !shards.iter().any(Shard::is_wanted) {
            return Ok(());
        }
        if shards.iter().filter(|shard| shard.is_present()).count() < self.data_shards {
            return Err(Error::TooFewShards);
        }
        match &self.codec {
            Codec::Matrix(codec) => codec.rebuild(shards)?,
            Codec::Leopard8(codec) => codec.rebuild(shards, size, &self.pool),
            Codec::Leopard16(codec) => codec.rebuild(shards, size, &self.pool),
        }
        Ok(())
    }

    /// Rebuilds shards step by step, while the shards of the block arrive.
    ///
    /// Every list has one entry per shard. `expected` marks the shards that will arrive, at least as many as there are
    /// data shards. `dst` holds a zeroed shard for every shard to rebuild, and `None` for the others. `input` holds the
    /// shards that this call adds. `dst` is complete after every marked shard came exactly once, in any order and in
    /// any number of calls.
    ///
    /// The first marked shards, as many as there are data shards, determine the block. The call ignores the rest.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidInput`] when a list has another length, when `input` holds a shard that is not
    ///   marked, or when `dst` holds one that is.
    /// - [`Error::TooFewShards`] when `expected` marks fewer shards than there are data shards.
    /// - [`Error::ShardSizeMismatch`] when two shards differ in length.
    /// - [`Error::SingularMatrix`] when the marked shards do not determine the block.
    /// - [`Error::NotSupported`] for a Leopard codec.
    pub fn decode_idx(
        &self,
        dst: &mut [Option<&mut [u8]>],
        expected: &[bool],
        input: &[Option<&[u8]>],
    ) -> Result<(), Error> {
        let codec = self.matrix_codec()?;
        let total = self.total_shards();
        if dst.len() != total || expected.len() != total || input.len() != total {
            return Err(Error::InvalidInput);
        }
        for index in 0..total {
            if input[index].is_some() && !expected[index] || dst[index].is_some() && expected[index]
            {
                return Err(Error::InvalidInput);
            }
        }
        let mut valid: Vec<usize> = (0..total).filter(|&index| expected[index]).collect();
        if valid.len() < self.data_shards {
            return Err(Error::TooFewShards);
        }
        valid.truncate(self.data_shards);
        let lengths = input.iter().flatten().map(|shard| shard.len());
        let mut lengths = lengths.chain(dst.iter().flatten().map(|shard| shard.len()));
        let size = lengths.next().unwrap_or(0);
        if lengths.any(|len| len != size) {
            return Err(Error::ShardSizeMismatch);
        }

        // A shard that comes in another call adds its part there.
        let (columns, inputs): (Vec<usize>, Vec<&[u8]>) = valid
            .iter()
            .enumerate()
            .filter_map(|(column, &index)| input[index].map(|shard| (column, shard)))
            .unzip();
        let targets: Vec<usize> = (0..total).filter(|&index| dst[index].is_some()).collect();
        let decode = codec.decode_matrix(&valid)?;
        if inputs.is_empty() || targets.is_empty() || size == 0 {
            return Ok(());
        }
        let rows = codec.rebuild_coefs(&decode, &targets);
        let coefs: Vec<u8> = rows
            .chunks(self.data_shards)
            .flat_map(|row| columns.iter().map(|&column| row[column]))
            .collect();
        let mut outputs: Vec<&mut [u8]> = dst
            .iter_mut()
            .flatten()
            .map(|shard| &mut shard[..])
            .collect();
        codec.code(&coefs, &inputs, &mut outputs, false);
        Ok(())
    }

    /// Joins two partial decodings of [`ReedSolomon::decode_idx`] that took different shards of one block with the same
    /// `expected`: it adds the shards of `input` to those of `dst`.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidInput`] when the lists differ in length, or when `dst` lacks a shard of `input`.
    /// - [`Error::ShardSizeMismatch`] when the two shards of a pair differ in length.
    /// - [`Error::NotSupported`] for a Leopard codec.
    pub fn merge_decoded(
        &self,
        dst: &mut [Option<&mut [u8]>],
        input: &[Option<&[u8]>],
    ) -> Result<(), Error> {
        let codec = self.matrix_codec()?;
        if dst.len() != input.len() {
            return Err(Error::InvalidInput);
        }
        for (into, from) in dst.iter().zip(input) {
            match (into, from) {
                (_, None) => {}
                (None, Some(_)) => return Err(Error::InvalidInput),
                (Some(into), Some(from)) if into.len() != from.len() => {
                    return Err(Error::ShardSizeMismatch);
                }
                (Some(_), Some(_)) => {}
            }
        }
        for (into, from) in dst.iter_mut().zip(input) {
            if let (Some(into), Some(from)) = (into, from) {
                codec.code(&[1], &[from], &mut [into], false);
            }
        }
        Ok(())
    }

    /// Allocates the shards of one block, each with `each` zeros. Every shard starts on a cache line, where the kernels
    /// are fastest.
    pub fn alloc_aligned(&self, each: usize) -> AlignedShards {
        AlignedShards::new(self.total_shards(), each)
    }

    fn per_shard(&self, block_len: usize) -> usize {
        block_len
            .div_ceil(self.data_shards)
            .next_multiple_of(self.shard_size_multiple())
    }

    /// The length of a buffer in which [`ReedSolomon::split`] can lay out a block of `block_len` bytes and its parity
    /// for the best speed.
    pub fn split_buffer_len(&self, block_len: usize) -> usize {
        Layout::wanted_len(
            self.data_shards,
            self.parity_shards,
            self.per_shard(block_len),
            self.spaced_shards,
        )
    }

    /// Cuts the first `block_len` bytes of `buf` into data shards and adds parity shards of zeros, all inside `buf`. A
    /// shard has the length of the block divided by the count of data shards, rounded up to a multiple of
    /// [`ReedSolomon::shard_size_multiple`]. Zeros fill the last data shard.
    ///
    /// With a buffer of [`ReedSolomon::split_buffer_len`] bytes, large shards are laid out for the caches: there is a
    /// gap in front of each parity shard. [`Options::spaced_shards`] adds gaps between the data shards, which copies
    /// them. A shorter buffer gets shards without gaps. The call may write to all of `buf` behind the block.
    ///
    /// # Errors
    ///
    /// - [`Error::ShortData`] when `block_len` is 0.
    /// - [`Error::BufferTooSmall`] when `buf` has no room for the shards.
    pub fn split<'a>(
        &self,
        buf: &'a mut [u8],
        block_len: usize,
    ) -> Result<Vec<&'a mut [u8]>, Error> {
        if block_len == 0 {
            return Err(Error::ShortData);
        }
        if buf.len() < block_len {
            return Err(Error::BufferTooSmall);
        }
        let per_shard = self.per_shard(block_len);
        let layout = Layout::of(
            self.data_shards,
            self.parity_shards,
            per_shard,
            self.spaced_shards,
            buf,
        );
        Ok(layout.ok_or(Error::BufferTooSmall)?.cut(buf, block_len))
    }

    /// Writes the first `out_size` bytes of the block to `dst` and returns that count. This is the inverse of
    /// [`ReedSolomon::split`] and reads only the data shards.
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when `shards` holds fewer shards than there are data shards.
    /// - [`Error::BufferTooSmall`] when `dst` is shorter than `out_size`.
    /// - [`Error::ReconstructRequired`] when a data shard that the call needs is empty.
    /// - [`Error::ShortData`] when the data shards hold fewer than `out_size` bytes.
    pub fn join(&self, dst: &mut [u8], shards: &[&[u8]], out_size: usize) -> Result<usize, Error> {
        if shards.len() < self.data_shards {
            return Err(Error::TooFewShards);
        }
        let mut out = dst.get_mut(..out_size).ok_or(Error::BufferTooSmall)?;
        // All checks come first, because a call that fails writes nothing.
        let mut left = out_size;
        for shard in &shards[..self.data_shards] {
            if left > 0 && shard.is_empty() {
                return Err(Error::ReconstructRequired);
            }
            left = left.saturating_sub(shard.len());
        }
        if left > 0 {
            return Err(Error::ShortData);
        }
        for shard in shards {
            let take = shard.len().min(out.len());
            let (head, rest) = out.split_at_mut(take);
            head.copy_from_slice(&shard[..take]);
            out = rest;
            if out.is_empty() {
                break;
            }
        }
        Ok(out_size)
    }

    /// The length of the shards of a complete block.
    fn check_block<Shard: AsRef<[u8]>>(&self, shards: &[Shard]) -> Result<usize, Error> {
        if shards.len() != self.total_shards() {
            return Err(Error::TooFewShards);
        }
        let size = check_shards(shards)?;
        if size % self.shard_size_multiple() != 0 {
            return Err(Error::InvalidShardSize);
        }
        Ok(size)
    }
}

impl MatrixCodec {
    fn row(&self, index: usize) -> &[u8] {
        &self.matrix[index * self.data_shards..][..self.data_shards]
    }

    /// The rows below the identity.
    fn parity_coefs(&self) -> &[u8] {
        &self.matrix[self.data_shards * self.data_shards..]
    }

    /// The columns `indices` of the parity rows, one row per parity shard.
    fn parity_columns(&self, indices: &[usize]) -> Vec<u8> {
        self.parity_coefs()
            .chunks(self.data_shards)
            .flat_map(|row| indices.iter().map(|&index| row[index]))
            .collect()
    }

    /// The matrix that computes the data shards from the shards `valid`.
    fn decode_matrix(&self, valid: &[usize]) -> Result<Arc<Matrix>, Error> {
        let inverse = || {
            let rows: Vec<&[u8]> = valid.iter().map(|&index| self.row(index)).collect();
            invert(&rows)
        };
        let decode = match &self.inverses {
            Some(cache) => {
                let key = pattern(valid.iter().copied());
                cache.get(key, |rows| rows.iter().map(Vec::len).sum(), inverse)
            }
            None => inverse().map(Arc::new),
        };
        decode.ok_or(Error::SingularMatrix)
    }

    /// The coefficients that compute the shards `targets` from the shards behind `decode`. `decode` gives the data
    /// shards. A parity shard is its row of the coding matrix times those.
    fn rebuild_coefs(&self, decode: &Matrix, targets: &[usize]) -> Vec<u8> {
        let mut coefs = vec![0u8; targets.len() * self.data_shards];
        for (row, &index) in coefs.chunks_mut(self.data_shards).zip(targets) {
            if index < self.data_shards {
                row.copy_from_slice(&decode[index]);
            } else {
                multiply_row_with_matrix(self.row(index), decode, row);
            }
        }
        coefs
    }

    /// The list has at least as many present shards as there are data shards.
    fn rebuild(&self, shards: &mut [Shard]) -> Result<(), Error> {
        let mut present = Vec::with_capacity(shards.len());
        let mut inputs: Vec<&[u8]> = Vec::with_capacity(shards.len());
        let mut targets = Vec::with_capacity(shards.len());
        let mut outputs: Vec<&mut [u8]> = Vec::with_capacity(shards.len());
        for (index, shard) in shards.iter_mut().enumerate() {
            match shard {
                // Any `data_shards` shards determine the block. The first ones that are present serve.
                Shard::Present(bytes) if inputs.len() < self.data_shards => {
                    present.push(index);
                    inputs.push(bytes);
                }
                Shard::Wanted(bytes) => {
                    targets.push(index);
                    outputs.push(bytes);
                }
                Shard::Present(_) | Shard::Lost => {}
            }
        }
        let decode = self.decode_matrix(&present)?;
        let coefs = self.rebuild_coefs(&decode, &targets);
        self.code(&coefs, &inputs, &mut outputs, true);
        Ok(())
    }

    /// Multiplies `coefs` with `inputs` into `outputs`, on one or more threads. All shards have one length.
    /// [`Kernel::code`] describes the arguments.
    fn code(&self, coefs: &[u8], inputs: &[&[u8]], outputs: &mut [&mut [u8]], clear: bool) {
        let kernel = &*self.kernel;
        if let ([input], true) = (inputs, clear && coefs.iter().all(|&coef| coef == 1)) {
            // With one data shard, the default matrix holds only ones. A copy is faster than any kernel.
            for output in outputs {
                output.copy_from_slice(input);
            }
            return;
        }
        let size = outputs.first().map_or(0, |output| output.len());
        let chunk = self.thread_chunk(size, inputs.len() + outputs.len());
        if chunk >= size {
            kernel.code(coefs, inputs, outputs, clear);
            return;
        }
        let mut parts = Vec::new();
        let mut rest_in = inputs.to_vec();
        let mut rest_out: Vec<&mut [u8]> = outputs.iter_mut().map(|o| &mut o[..]).collect();
        for _ in 0..(size - 1) / chunk {
            let (part_in, behind): (Vec<_>, Vec<_>) = rest_in
                .into_iter()
                .map(|shard| shard.split_at(chunk))
                .unzip();
            rest_in = behind;
            let (part_out, behind): (Vec<_>, Vec<_>) = rest_out
                .into_iter()
                .map(|shard| shard.split_at_mut(chunk))
                .unzip();
            rest_out = behind;
            parts.push((part_in, part_out));
        }
        parts.push((rest_in, rest_out));
        let threads = parts.len();
        let parts = Mutex::new(parts);
        let next = || parts.lock().unwrap_or_else(PoisonError::into_inner).pop();
        let work = || {
            while let Some((inputs, mut outputs)) = next() {
                kernel.code(coefs, &inputs, &mut outputs, clear);
            }
        };
        std::thread::scope(|scope| {
            for _ in 1..threads {
                // When the system refuses a thread, the others do its part.
                if Builder::new().spawn_scoped(scope, work).is_err() {
                    break;
                }
            }
            work();
        });
    }

    /// The bytes per shard for one thread, in a call over `shards` shards of `size` bytes.
    fn thread_chunk(&self, size: usize, shards: usize) -> usize {
        if self.max_threads <= 1 || size == 0 {
            return size;
        }
        let least = match self.min_split_size {
            0 => THREAD_BLOCK.div_ceil(shards),
            bytes => bytes,
        };
        size.div_ceil(self.max_threads)
            .max(least)
            .min(size)
            .next_multiple_of(THREAD_UNIT)
    }
}

/// The sum of the two counts, checked for a data shard and for an overflow.
fn check_counts(data_shards: usize, parity_shards: usize) -> Result<usize, Error> {
    if data_shards == 0 {
        return Err(Error::InvalidShardCount);
    }
    data_shards
        .checked_add(parity_shards)
        .ok_or(Error::TooManyShards)
}

/// The length that all shards have. It is an error when they are all empty or differ in length.
fn check_shards<Shard: AsRef<[u8]>>(shards: &[Shard]) -> Result<usize, Error> {
    let lengths = || shards.iter().map(|shard| shard.as_ref().len());
    let size = lengths().find(|&len| len != 0).ok_or(Error::NoShardData)?;
    if lengths().any(|len| len != size) {
        return Err(Error::ShardSizeMismatch);
    }
    Ok(size)
}
