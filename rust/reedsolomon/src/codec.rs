//! The codec of one shape, which every call of a caller goes through.

use crate::cache::{Cache, Pattern, pattern};
use crate::layout::{AlignedShards, Layout};
use crate::leopard::{Leopard, UNIT};
use crate::matrix::{Matrix, coding_matrix, invert, multiply_row_with_matrix};
use crate::pool::Pool;
use crate::shard::{Shard, fill_lost};
use crate::{CodecKind, Error, Kernel, MAX_SHARDS, Options};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::Builder;

/// The encoder and decoder of one shape: a number of data shards and a number of parity shards.
///
/// Building the value costs more than coding a small block, so build it once per shape and reuse it. It
/// is `Send` and `Sync`, so several threads can code with one value.
///
/// A codec keeps the scratch memory of its finished calls for the next ones, up to 64 MiB.
#[derive(Debug)]
pub struct ReedSolomon {
    data_shards: usize,
    parity_shards: usize,
    /// Whether [`ReedSolomon::split`] may move the data shards.
    spaced_shards: bool,
    codec: Codec,
    /// The scratch memory of finished calls.
    pool: Pool,
}

/// The most bytes of scratch memory that a codec keeps between its calls.
const MAX_POOL: usize = 64 << 20;

/// The codec that codes the blocks of a shape.
#[derive(Debug)]
enum Codec {
    Matrix(MatrixCodec),
    Leopard8(Leopard<u8>),
    Leopard16(Leopard<u16>),
}

/// The codec that multiplies with a coding matrix.
#[derive(Debug)]
struct MatrixCodec {
    data_shards: usize,
    /// The coding matrix flat and row-major, the data rows above the parity rows. A row is
    /// `data_shards` bytes wide.
    matrix: Vec<u8>,
    kernel: Box<dyn Kernel>,
    /// The matrices this codec inverted, or `None` where the caller turned the cache off.
    inverses: Option<Cache<Pattern, Matrix>>,
    max_threads: usize,
    /// The bytes of each shard that a thread gets at least, or 0 for [`THREAD_BLOCK`].
    min_split_size: usize,
}

/// The bytes of a block that a thread codes at least. On an Intel Core i9-11900K with Linux, the start and the end of
/// one thread take the time of coding 1.6 MiB, and the threads share the bandwidth of the memory.
const THREAD_BLOCK: usize = 4 << 20;

/// The bytes of a shard that a thread codes are a multiple of this. One pass of every kernel divides it,
/// so only the last thread codes a rest below one pass.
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

    /// The number of data shards of the shape.
    pub fn data_shards(&self) -> usize {
        self.data_shards
    }

    /// The number of parity shards of the shape.
    pub fn parity_shards(&self) -> usize {
        self.parity_shards
    }

    /// The number of data and parity shards together.
    pub fn total_shards(&self) -> usize {
        self.data_shards + self.parity_shards
    }

    /// The number of bytes that a shard size has to be a multiple of: 64 for a Leopard codec, and 1 for
    /// the matrix codec.
    pub fn shard_size_multiple(&self) -> usize {
        match self.codec {
            Codec::Matrix(_) => 1,
            Codec::Leopard8(_) | Codec::Leopard16(_) => UNIT,
        }
    }

    /// The coding matrix row of shard `index`, which is the row that produces that shard. A Leopard codec
    /// has no matrix and answers `None`.
    ///
    /// # Panics
    ///
    /// When `index` is not a shard of the shape.
    pub fn matrix_row(&self, index: usize) -> Option<&[u8]> {
        assert!(
            index < self.total_shards(),
            "the shape has no shard {index}"
        );
        self.matrix_codec().ok().map(|codec| codec.row(index))
    }

    /// The name of the code that codes the blocks of this encoder.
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

    /// Fills the parity shards of `shards`, which holds the data shards followed by the parity
    /// shards, all of one block and all the same length. The data shards do not change.
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when `shards` does not hold exactly the shards of the shape.
    /// - [`Error::NoShardData`] when every shard is empty.
    /// - [`Error::ShardSizeMismatch`] when the shards are not all the same length.
    /// - [`Error::InvalidShardSize`] when that length is not a multiple of
    ///   [`ReedSolomon::shard_size_multiple`].
    pub fn encode(&self, shards: &mut [&mut [u8]]) -> Result<(), Error> {
        self.check_block(shards)?;
        let (data, parity) = shards.split_at_mut(self.data_shards);
        let data: Vec<&[u8]> = data.iter().map(|shard| &shard[..]).collect();
        self.encode_parity(&data, parity);
        Ok(())
    }

    /// Fills `parity` from the data shards of a block that [`ReedSolomon::check_block`] accepted.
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

    /// Adds the parity of one data shard into `parity`, so a caller can encode a block as its data shards
    /// arrive. The call multiplies `data_shard`, which is data shard `index` of the block, and adds the
    /// products into the parity shards. The caller zeroes the parity shards before the first call and
    /// hands every data shard exactly once, in any order.
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when `parity` does not hold exactly the parity shards of the shape.
    /// - [`Error::InvalidShardCount`] when `index` is not a data shard.
    /// - [`Error::NoShardData`] when every parity shard is empty.
    /// - [`Error::ShardSizeMismatch`] when the shards are not all the same length.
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

    /// Changes `parity` for the data shards of the block that changed. `old_data` and `new_data` hold one
    /// entry per data shard: the bytes the block had and the bytes it has now. A shard that did not change
    /// is empty in `new_data`, and the call then ignores its entry in `old_data`.
    ///
    /// The call reads both versions and leaves them as they are.
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when a list does not hold exactly the shards of the shape.
    /// - [`Error::NoShardData`] when every shard of `parity` or of `new_data` is empty.
    /// - [`Error::ShardSizeMismatch`] when a shard that the call uses has another length than the first
    ///   parity shard with bytes.
    /// - [`Error::InvalidInput`] when a changed shard is empty in `old_data`.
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
        // A shape without parity shards still gets its lists checked.
        let size = match parity.is_empty() {
            true => old_data.iter().map(|shard| shard.len()).max().unwrap_or(0),
            false => check_shards(parity)?,
        };
        // The parity of a block is linear, so adding the parity of the old and of the new version of a
        // shard takes the old one out and puts the new one in.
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

    /// Reports whether the parity shards of `shards` are the parity bytes of its data shards, which
    /// is how a reader finds out that a block it read is intact.
    ///
    /// # Errors
    ///
    /// The same errors as [`ReedSolomon::encode`].
    pub fn verify(&self, shards: &[&[u8]]) -> Result<bool, Error> {
        let size = self.check_block(shards)?;
        let (data, parity) = shards.split_at(self.data_shards);
        let mut computed = self.pool.take(parity.len(), size);
        self.encode_parity(data, &mut computed.shards_mut());
        let is_equal = computed.shards() == parity;
        self.pool.put(computed);
        Ok(is_equal)
    }

    /// Rebuilds every shard of `shards` that is missing, which is `None` or an empty `Vec`. A
    /// rebuilt shard is filled with the bytes of the block, so it comes back as `Some` with the
    /// shard size. `shards` holds the data shards followed by the parity shards, as in
    /// [`ReedSolomon::encode`]. An empty `Vec` with room for a shard keeps its memory.
    ///
    /// The shards that are present are not changed, and their integrity is not checked. Call
    /// [`ReedSolomon::verify`] afterwards for that.
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when `shards` does not hold exactly the shards of the shape, or when
    ///   fewer shards are present than there are data shards.
    /// - [`Error::NoShardData`] when every shard is empty.
    /// - [`Error::ShardSizeMismatch`] when the present shards are not all the same length.
    /// - [`Error::InvalidShardSize`] when that length is not a multiple of
    ///   [`ReedSolomon::shard_size_multiple`].
    /// - [`Error::SingularMatrix`] when the present shards cannot produce the missing ones.
    pub fn reconstruct(&self, shards: &mut [Option<Vec<u8>>]) -> Result<(), Error> {
        fill_lost(shards, |_| true, |list| self.rebuild(list))
    }

    /// Rebuilds the missing data shards of `shards` and leaves the missing parity shards empty,
    /// which is what a reader that only wants the object needs.
    ///
    /// # Errors
    ///
    /// The same errors as [`ReedSolomon::reconstruct`].
    pub fn reconstruct_data(&self, shards: &mut [Option<Vec<u8>>]) -> Result<(), Error> {
        let is_data = |index| index < self.data_shards;
        fill_lost(shards, is_data, |list| self.rebuild(list))
    }

    /// Rebuilds the missing shards of `shards` that `required` names, and leaves every other missing shard
    /// empty. `required` holds one entry per shard of the shape, or one entry per data shard.
    ///
    /// # Errors
    ///
    /// The same errors as [`ReedSolomon::reconstruct`], and [`Error::InvalidInput`] when `required` has
    /// another length.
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

    /// Rebuilds the [`Shard::Wanted`] shards of a block in the buffers of the caller, from the
    /// [`Shard::Present`] ones. `shards` holds the data shards followed by the parity shards.
    ///
    /// This is the call behind the other rebuilds, for a caller that keeps its own buffers. It codes fastest
    /// where every buffer starts on a cache line, as the ones of [`ReedSolomon::alloc_aligned`] do.
    ///
    /// ```
    /// use reedsolomon::{ReedSolomon, Shard};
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
    /// The same errors as [`ReedSolomon::reconstruct`]. A call that fails writes to no buffer.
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

    /// Adds the shards of `input` to the partial decoding in `dst`, so a reader can rebuild shards as the
    /// shards of a block arrive.
    ///
    /// Every list holds one entry per shard of the shape. `expected` names the shards that the caller will
    /// hand in, each exactly once, in one call or in several. `dst` holds a shard, zeroed before the first
    /// call, for every shard to rebuild. It holds `None` elsewhere, and always for an expected shard.
    /// The first shards of `expected`, as many as the shape has data shards, determine the block. The call
    /// ignores the ones behind them.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidInput`] when a list has another length, when `input` holds a shard that is not
    ///   expected, or when `dst` holds an expected one.
    /// - [`Error::TooFewShards`] when `expected` names fewer shards than there are data shards.
    /// - [`Error::ShardSizeMismatch`] when the shards are not all the same length.
    /// - [`Error::SingularMatrix`] when the expected shards do not determine the block.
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

        // Only the shards that this call carries are inputs, so the coefficient rows keep the columns of
        // those shards.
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

    /// Adds the shards of `input` into the shards of `dst`, which joins two partial decodings of
    /// [`ReedSolomon::decode_idx`] that each took some shards of one block.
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

    /// Allocates the shards of one block of the shape, each of `each` zeros and each at the start of a
    /// cache line.
    pub fn alloc_aligned(&self, each: usize) -> AlignedShards {
        AlignedShards::new(self.total_shards(), each)
    }

    /// The bytes one shard of a block of `block_len` bytes holds.
    fn per_shard(&self, block_len: usize) -> usize {
        block_len
            .div_ceil(self.data_shards)
            .next_multiple_of(self.shard_size_multiple())
    }

    /// The length a buffer needs so that [`ReedSolomon::split`] can lay a block of `block_len` bytes
    /// and its parity inside it at the places that code fastest.
    pub fn split_buffer_len(&self, block_len: usize) -> usize {
        Layout::wanted_len(
            self.data_shards,
            self.parity_shards,
            self.per_shard(block_len),
            self.spaced_shards,
        )
    }

    /// Cuts the first `block_len` bytes of `buf` into the shards of the shape and returns them, the
    /// data shards followed by the parity shards. The shards are views into `buf`, which the caller
    /// must therefore keep unchanged while it holds them.
    ///
    /// Every shard holds the length of the block divided by the data shards, rounded up to a multiple of
    /// [`ReedSolomon::shard_size_multiple`]. The call writes zeros behind the last byte of the block and
    /// into every parity shard.
    ///
    /// The shards of some sizes compete for the same sets of the cache, or start in the middle of a cache
    /// line. The call then moves the parity shards apart, which copies nothing.
    /// [`Options::spaced_shards`] lets it move the data shards too. That needs the room that
    /// [`ReedSolomon::split_buffer_len`] reports. Without that room the shards stay back to back. The call
    /// may write to every byte of `buf` behind the block.
    ///
    /// # Errors
    ///
    /// [`Error::ShortData`] when `block_len` is 0, and [`Error::BufferTooSmall`] when `buf` is
    /// shorter than the block or has no room for the shards.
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

    /// Copies the data shards of `shards` to the front of `dst`, up to `out_size` bytes, and returns
    /// how many bytes it wrote. This is the inverse of [`ReedSolomon::split`].
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when `shards` holds fewer than the data shards of the shape.
    /// - [`Error::BufferTooSmall`] when `dst` is shorter than `out_size`.
    /// - [`Error::ReconstructRequired`] when a data shard with bytes of the block is empty.
    ///   [`ReedSolomon::reconstruct_data`] fills such a shard in.
    /// - [`Error::ShortData`] when the data shards together hold fewer than `out_size` bytes.
    pub fn join(&self, dst: &mut [u8], shards: &[&[u8]], out_size: usize) -> Result<usize, Error> {
        if shards.len() < self.data_shards {
            return Err(Error::TooFewShards);
        }
        let mut out = dst.get_mut(..out_size).ok_or(Error::BufferTooSmall)?;
        // A call that fails writes nothing, so the lengths come first.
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

    /// The shard size of a call that hands every shard of a block.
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
    /// The coding matrix row of shard `index`.
    fn row(&self, index: usize) -> &[u8] {
        &self.matrix[index * self.data_shards..][..self.data_shards]
    }

    /// The rows below the identity, which are the coefficients of an encode.
    fn parity_coefs(&self) -> &[u8] {
        &self.matrix[self.data_shards * self.data_shards..]
    }

    /// The columns of the parity rows that `indices` names, one row per parity shard.
    fn parity_columns(&self, indices: &[usize]) -> Vec<u8> {
        self.parity_coefs()
            .chunks(self.data_shards)
            .flat_map(|row| indices.iter().map(|&index| row[index]))
            .collect()
    }

    /// The inverse of the rows of the shards that `valid` names, one per data shard.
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

    /// The coefficient rows that turn the shards behind `decode` into the shards of `targets`. A data shard
    /// takes its row of the inverse, and a parity shard takes its coding row times the inverse.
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

    /// Rebuilds the wanted shards of a list with at least as many present shards as the shape has data shards.
    fn rebuild(&self, shards: &mut [Shard]) -> Result<(), Error> {
        let mut present = Vec::with_capacity(shards.len());
        let mut inputs: Vec<&[u8]> = Vec::with_capacity(shards.len());
        let mut targets = Vec::with_capacity(shards.len());
        let mut outputs: Vec<&mut [u8]> = Vec::with_capacity(shards.len());
        for (index, shard) in shards.iter_mut().enumerate() {
            match shard {
                // The first present shards, as many as there are data shards, are the inputs.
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

    /// Multiplies `coefs` with `inputs` into `outputs`, on as many threads as the options and the size of
    /// the block allow. Every shard has the same length. See [`Kernel::code`] for the arguments.
    fn code(&self, coefs: &[u8], inputs: &[&[u8]], outputs: &mut [&mut [u8]], clear: bool) {
        let kernel = &*self.kernel;
        if let ([input], true) = (inputs, clear && coefs.iter().all(|&coef| coef == 1)) {
            // One input with coefficients of one is a copy, which beats every kernel.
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
                // The threads that run take the parts of a thread that the system refuses.
                if Builder::new().spawn_scoped(scope, work).is_err() {
                    break;
                }
            }
            work();
        });
    }

    /// The bytes of each shard that one thread codes, for a call over `shards` shards of `size` bytes.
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

/// The two counts together, for a shape with a data shard and a sum that does not overflow.
fn check_counts(data_shards: usize, parity_shards: usize) -> Result<usize, Error> {
    if data_shards == 0 {
        return Err(Error::InvalidShardCount);
    }
    data_shards
        .checked_add(parity_shards)
        .ok_or(Error::TooManyShards)
}

/// The one shard length of a call, which is the length of the first shard that holds a byte.
///
/// # Errors
///
/// [`Error::NoShardData`] when every shard is empty, and [`Error::ShardSizeMismatch`] when a shard
/// has another length than that first one.
fn check_shards<Shard: AsRef<[u8]>>(shards: &[Shard]) -> Result<usize, Error> {
    let lengths = || shards.iter().map(|shard| shard.as_ref().len());
    let size = lengths().find(|&len| len != 0).ok_or(Error::NoShardData)?;
    if lengths().any(|len| len != size) {
        return Err(Error::ShardSizeMismatch);
    }
    Ok(size)
}
