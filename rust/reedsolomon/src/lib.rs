//! A Reed-Solomon erasure codec for the block layout of MinIO.
//!
//! The codec is the portable core of the Go package `github.com/klauspost/reedsolomon`. It builds
//! the same coding matrices and writes the same parity bytes as that package. A reader written in
//! Rust can therefore decode an object that MinIO encoded with the Go codec. Every matrix, every
//! parity shard and every reconstruction the tests check here comes from vectors that the Go package
//! wrote into `testdata/vectors.bin`. `cargo xtask vectors` writes that file again.
//!
//! A block is cut into shards by [`ReedSolomon::split`], which lays them out inside one buffer the
//! way the Go `Split` does, and [`ReedSolomon::encode`] fills the parity shards of that layout.
//! [`ReedSolomon::reconstruct`] rebuilds shards that a reader lost.
//!
//! ```
//! use reedsolomon::ReedSolomon;
//!
//! let (data, parity) = (4, 2);
//! let rs = ReedSolomon::new(data, parity).unwrap();
//! let block = vec![7u8; 4096];
//!
//! // One buffer for the block and its parity, as a caller that reuses its buffer does.
//! let mut buf = vec![0u8; rs.split_buffer_len(block.len())];
//! buf[..block.len()].copy_from_slice(&block);
//! let mut shards = rs.split(&mut buf, block.len()).unwrap();
//! rs.encode(&mut shards).unwrap();
//! assert!(rs.verify(&shards.iter().map(|s| &s[..]).collect::<Vec<_>>()).unwrap());
//! ```

// The machine code of the generated kernels is called through `unsafe`, which the one module that
// holds those calls allows itself. Everywhere else the crate holds no `unsafe`.
#![deny(unsafe_code)]

/// The field tables the codec multiplies with, which a kernel of its own also needs.
pub mod gf256;
mod kernel;
mod matrix;

#[cfg(any(
    all(
        target_arch = "aarch64",
        target_endian = "little",
        target_pointer_width = "64",
        target_os = "linux"
    ),
    all(
        target_arch = "x86_64",
        target_pointer_width = "64",
        any(target_os = "linux", target_os = "windows")
    ),
))]
mod machine;
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_pointer_width = "64",
    target_os = "linux"
))]
pub mod neon;
#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(target_os = "linux", target_os = "windows")
))]
pub mod x86;

pub use kernel::Kernel;
pub use kernel::TableKernel;

use crate::matrix::{build_matrix, build_matrix_cauchy, invert, multiply_row_with_matrix};

/// The largest number of data and parity shards together, which is the number of elements of the
/// field the codec multiplies in.
pub const MAX_SHARDS: usize = 256;

/// The page size that decides whether the shards of a block collide in the cache, in bytes.
const PAGE_SIZE: usize = 4096;

/// The kernel a codec built by [`ReedSolomon::new`] codes its blocks with.
///
/// On Linux for arm64 it is `neon::NeonKernel`, and on Linux or Windows for amd64 it is
/// `x86::X86Kernel`. Both run the machine code that `cargo xtask lower` wrote, and both pick their table
/// once from the CPU features. Every other target starts with the portable kernel. macOS for amd64 is one
/// of them, because a Mach-O object names its symbols with a leading underscore and the generated labels
/// have none. The kernels read shard lists of 64-bit pointers, so the targets with other pointers start
/// with the portable kernel too.
fn default_kernel() -> Box<dyn Kernel> {
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_pointer_width = "64",
        target_os = "linux"
    ))]
    {
        Box::new(neon::NeonKernel::new())
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_pointer_width = "64",
        any(target_os = "linux", target_os = "windows")
    ))]
    {
        Box::new(x86::X86Kernel::new())
    }
    #[cfg(not(any(
        all(
            target_arch = "aarch64",
            target_endian = "little",
            target_pointer_width = "64",
            target_os = "linux"
        ),
        all(
            target_arch = "x86_64",
            target_pointer_width = "64",
            any(target_os = "linux", target_os = "windows")
        ),
    )))]
    {
        Box::new(TableKernel)
    }
}

/// The smallest shard size that gets padding between the shards of a block, in bytes. Shards below
/// it fit in the small caches together, so they keep their layout.
const MIN_PADDED: usize = 16 * 1024;

/// The distance, in bytes, that padding puts between two shards of one block: one page, plus one
/// cache line. The padding keeps two shards of one block from starting at the same offset inside a
/// page.
const SHARD_PAD: usize = PAGE_SIZE + 64;

/// Which coding matrix the encoder builds, which decides the parity bytes and the recovery of a
/// shape. The Go package offers both matrices as options to `New`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum MatrixKind {
    /// The default matrix of the Go package: a Vandermonde matrix scaled so that its top square
    /// became the identity.
    #[default]
    Vandermonde,
    /// The Cauchy matrix of the Go option `WithCauchyMatrix`: the identity on top of a Cauchy
    /// matrix.
    Cauchy,
}

/// What went wrong in a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The caller asked for a codec with no data shard.
    InvalidShardCount,
    /// Data and parity shards together are more than [`MAX_SHARDS`].
    TooManyShards,
    /// The call got a different number of shards than the codec was built for, or too few shards
    /// are present to rebuild the ones that are missing.
    TooFewShards,
    /// Every shard of the call is empty, so there is no block to work on.
    NoShardData,
    /// The shards of the call are not all the same size.
    ShardSizeMismatch,
    /// The matrix of the shape cannot be inverted, so the shape cannot recover its shards.
    SingularMatrix,
    /// A buffer is too short for what the call needs from it. See [`ReedSolomon::split_buffer_len`]
    /// for the length `split` needs, and [`Error::ShortData`] for a block that is short.
    BufferTooSmall,
    /// The data shards do not hold the number of bytes that [`ReedSolomon::join`] was asked for.
    ShortData,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::InvalidShardCount => "cannot build a codec with less than one data shard",
            Error::TooManyShards => {
                "cannot build a codec with more than 256 data and parity shards"
            }
            Error::TooFewShards => "too few shards given",
            Error::NoShardData => "no shard data",
            Error::ShardSizeMismatch => "shard sizes do not match",
            Error::SingularMatrix => "the coding matrix of the shape is singular",
            Error::BufferTooSmall => "buffer is too small for the shards",
            Error::ShortData => "not enough data to fill the number of requested shards",
        };
        f.write_str(text)
    }
}

impl std::error::Error for Error {}

/// The encoder and decoder of one shape: a number of data shards, a number of parity shards, and
/// the coding matrix of both.
///
/// The value holds the matrix and the kernel, so build it once per shape and reuse it, as the Go
/// package does. It is `Send` and `Sync`, so several threads can encode with one encoder.
#[derive(Debug)]
pub struct ReedSolomon {
    data_shards: usize,
    parity_shards: usize,
    /// The coding matrix flat and row-major, the data rows above the parity rows. A row is
    /// `data_shards` bytes wide, so the row of shard `index` starts at the product of `index` and
    /// `data_shards`.
    matrix: Vec<u8>,
    kernel: Box<dyn Kernel>,
}

impl ReedSolomon {
    /// Builds the codec of a shape with the default matrix of the Go package.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidShardCount`] when `data_shards` is 0, and [`Error::TooManyShards`] when
    /// `data_shards + parity_shards` is more than [`MAX_SHARDS`].
    ///
    /// # Panics
    ///
    /// Never. A shape that is too large is an error, not a panic.
    pub fn new(data_shards: usize, parity_shards: usize) -> Result<Self, Error> {
        Self::with_matrix(data_shards, parity_shards, MatrixKind::default())
    }

    /// Builds the codec of a shape with the Cauchy matrix, which is what the Go option
    /// `WithCauchyMatrix` asks for.
    ///
    /// # Errors
    ///
    /// The same errors as [`ReedSolomon::new`].
    pub fn new_cauchy(data_shards: usize, parity_shards: usize) -> Result<Self, Error> {
        Self::with_matrix(data_shards, parity_shards, MatrixKind::Cauchy)
    }

    /// Builds the codec of a shape with the matrix kind you name, with the kernel a new codec starts
    /// with.
    ///
    /// # Errors
    ///
    /// The same errors as [`ReedSolomon::new`].
    pub fn with_matrix(
        data_shards: usize,
        parity_shards: usize,
        kind: MatrixKind,
    ) -> Result<Self, Error> {
        Self::with_kernel(data_shards, parity_shards, kind, default_kernel())
    }

    /// Builds the codec of a shape and chooses `kernel` as the kernel that codes its blocks. This is
    /// the one place a kernel is chosen, which is where a faster kernel joins.
    ///
    /// The kernel you name is the kernel the codec runs, so a codec built here with
    /// [`TableKernel`] codes every block with the portable kernel, whatever the CPU has.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidShardCount`] when `data_shards` is 0, and [`Error::TooManyShards`] when
    /// `data_shards + parity_shards` is more than [`MAX_SHARDS`].
    pub fn with_kernel(
        data_shards: usize,
        parity_shards: usize,
        kind: MatrixKind,
        kernel: Box<dyn Kernel>,
    ) -> Result<Self, Error> {
        if data_shards == 0 {
            return Err(Error::InvalidShardCount);
        }
        let total_shards = data_shards
            .checked_add(parity_shards)
            .filter(|&total| total <= MAX_SHARDS)
            .ok_or(Error::TooManyShards)?;
        let rows = match kind {
            MatrixKind::Vandermonde => {
                build_matrix(data_shards, total_shards).ok_or(Error::SingularMatrix)?
            }
            MatrixKind::Cauchy => build_matrix_cauchy(data_shards, total_shards),
        };
        let mut matrix = Vec::with_capacity(total_shards * data_shards);
        for row in &rows {
            matrix.extend_from_slice(row);
        }
        Ok(Self {
            data_shards,
            parity_shards,
            matrix,
            kernel,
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

    /// The coding matrix row of shard `index`, which is the row that produces that shard.
    ///
    /// # Panics
    ///
    /// When `index` is not a shard of the shape.
    pub fn matrix_row(&self, index: usize) -> &[u8] {
        assert!(
            index < self.total_shards(),
            "the shape has no shard {index}"
        );
        let width = self.data_shards;
        &self.matrix[index * width..(index + 1) * width]
    }

    /// The rows of the coding matrix below the identity, flat and row-major, which is the
    /// coefficient matrix of an encode of the parity shards.
    fn parity_coefs(&self) -> &[u8] {
        &self.matrix[self.data_shards * self.data_shards..]
    }

    /// The name of the kernel that codes the blocks of this encoder.
    pub fn kernel_name(&self) -> &'static str {
        self.kernel.name()
    }

    /// Fills the parity shards of `shards`, which holds the data shards followed by the parity
    /// shards, all of one block and all the same length. The data shards do not change.
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when `shards` does not hold exactly the shards of the shape.
    /// - [`Error::NoShardData`] when every shard is empty.
    /// - [`Error::ShardSizeMismatch`] when the shards are not all the same length.
    pub fn encode(&self, shards: &mut [&mut [u8]]) -> Result<(), Error> {
        if shards.len() != self.total_shards() {
            return Err(Error::TooFewShards);
        }
        check_shards(shards)?;
        if self.parity_shards == 0 {
            return Ok(());
        }
        let (data, parity) = shards.split_at_mut(self.data_shards);
        let inputs: Vec<&[u8]> = data.iter().map(|s| &s[..]).collect();
        self.kernel.code(self.parity_coefs(), &inputs, parity, true);
        Ok(())
    }

    /// Reports whether the parity shards of `shards` are the parity bytes of its data shards, which
    /// is how a reader finds out that a block it read is intact.
    ///
    /// # Errors
    ///
    /// The same errors as [`ReedSolomon::encode`].
    pub fn verify(&self, shards: &[&[u8]]) -> Result<bool, Error> {
        if shards.len() != self.total_shards() {
            return Err(Error::TooFewShards);
        }
        let size = check_shards(shards)?;
        if self.parity_shards == 0 {
            return Ok(true);
        }
        let mut scratch = vec![0u8; self.parity_shards * size];
        let mut outputs: Vec<&mut [u8]> = scratch.chunks_mut(size).collect();
        let inputs = &shards[..self.data_shards];
        self.kernel
            .code(self.parity_coefs(), inputs, &mut outputs, true);
        Ok(scratch
            .chunks(size)
            .zip(&shards[self.data_shards..])
            .all(|(calc, want)| calc == *want))
    }

    /// Rebuilds every shard of `shards` that is missing, which is `None` or an empty `Vec`. A
    /// rebuilt shard is filled with the bytes of the block, so it comes back as `Some` with the
    /// shard size. `shards` holds the data shards followed by the parity shards, as in
    /// [`ReedSolomon::encode`].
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
    /// - [`Error::SingularMatrix`] when the present shards cannot produce the missing ones.
    pub fn reconstruct(&self, shards: &mut [Option<Vec<u8>>]) -> Result<(), Error> {
        self.reconstruct_shards(shards, false)
    }

    /// Rebuilds the missing data shards of `shards` and leaves the missing parity shards empty,
    /// which is what a reader that only wants the object needs. A present data shard is not changed,
    /// and a missing one is filled.
    ///
    /// # Errors
    ///
    /// The same errors as [`ReedSolomon::reconstruct`].
    pub fn reconstruct_data(&self, shards: &mut [Option<Vec<u8>>]) -> Result<(), Error> {
        self.reconstruct_shards(shards, true)
    }

    /// The work of [`ReedSolomon::reconstruct`], where `data_only` drops the parity shards.
    fn reconstruct_shards(
        &self,
        shards: &mut [Option<Vec<u8>>],
        data_only: bool,
    ) -> Result<(), Error> {
        let total = self.total_shards();
        if shards.len() != total {
            return Err(Error::TooFewShards);
        }

        // The first `data_shards` present shards, in the order of their indices, are the rows the
        // decoder inverts, and every missing shard is one it has to write back. A shard of a
        // different length than the first present one is an error here.
        let mut present = Vec::with_capacity(self.data_shards);
        let mut missing = Vec::new();
        let mut size = 0;
        for (index, shard) in shards.iter().enumerate() {
            if is_present(shard) {
                let len = shard.as_ref().map_or(0, Vec::len);
                if present.is_empty() {
                    size = len;
                } else if len != size {
                    return Err(Error::ShardSizeMismatch);
                }
                if present.len() < self.data_shards {
                    present.push(index);
                }
            } else {
                missing.push(index);
            }
        }

        if present.is_empty() {
            return Err(Error::NoShardData);
        }

        // The shards this call writes: every missing one, or only the missing data shards where the
        // caller asked for the data of the block. `missing` is in ascending order.
        let last = if data_only { self.data_shards } else { total };
        let targets = &missing[..missing.partition_point(|&index| index < last)];
        if targets.is_empty() {
            return Ok(());
        }
        if present.len() < self.data_shards {
            return Err(Error::TooFewShards);
        }

        let decode = invert(&self.matrix_rows(&present)).ok_or(Error::SingularMatrix)?;

        // The coefficient rows of the targets stand one behind the other, which is the form the
        // kernel reads. A data shard takes its row of the inverted matrix. A parity shard takes its
        // row of the coding matrix, folded through the inverted matrix.
        let mut coefs = vec![0u8; targets.len() * self.data_shards];
        for (row, &index) in coefs.chunks_mut(self.data_shards).zip(targets) {
            if index < self.data_shards {
                row.copy_from_slice(&decode[index]);
            } else {
                multiply_row_with_matrix(self.matrix_row(index), &decode, row);
            }
        }

        // A missing shard gets its bytes in the capacity it already holds where that is enough, as
        // in the Go package.
        for &index in targets {
            let slot = &mut shards[index];
            match slot {
                Some(vec) if vec.capacity() >= size => {
                    vec.clear();
                    vec.resize(size, 0);
                }
                _ => *slot = Some(vec![0u8; size]),
            }
        }

        // One walk over the shards collects the inputs and the outputs of the kernel. The inputs are
        // the shards of `present`, and the outputs are the targets, both in ascending order. Each
        // target holds bytes at this point, so the two lists decide the role of a shard.
        let mut inputs: Vec<&[u8]> = Vec::with_capacity(present.len());
        let mut outputs: Vec<&mut [u8]> = Vec::with_capacity(targets.len());
        for (index, slot) in shards.iter_mut().enumerate() {
            let Some(shard) = slot.as_deref_mut() else {
                continue;
            };
            if present.binary_search(&index).is_ok() {
                inputs.push(shard);
            } else if targets.binary_search(&index).is_ok() {
                outputs.push(shard);
            }
        }
        self.kernel.code(&coefs, &inputs, &mut outputs, true);
        Ok(())
    }

    /// The rows of the coding matrix of the shards named by `indices`, as views into the matrix.
    fn matrix_rows(&self, indices: &[usize]) -> Vec<&[u8]> {
        indices
            .iter()
            .map(|&index| self.matrix_row(index))
            .collect()
    }

    /// The length a buffer needs so that [`ReedSolomon::split`] can lay a block of `block_len` bytes
    /// and its parity inside it.
    pub fn split_buffer_len(&self, block_len: usize) -> usize {
        let per_shard = per_shard(block_len, self.data_shards);
        let gap = stride_gap(per_shard, self.parity_shards);
        self.total_shards() * per_shard + self.parity_shards * gap
    }

    /// Cuts the first `block_len` bytes of `buf` into the shards of the shape and returns them, the
    /// data shards followed by the parity shards. The shards are views into `buf`, which the caller
    /// must therefore keep unchanged while it holds them.
    ///
    /// A shard is `per_shard` bytes long, so the last data shard holds the last bytes of the block
    /// followed by zeros, which are written here. Every parity shard is zeroed, ready for
    /// [`ReedSolomon::encode`].
    ///
    /// The layout is the layout of the Go `Split`, so the two codecs put a block in the same places
    /// of a buffer. The shards follow each other in `buf`. When the shard size is a multiple of the
    /// page size, every shard would start at the same offset inside a page and compete for the same
    /// cache sets. The parity shards therefore move apart by `SHARD_PAD` bytes each, which is what
    /// the Go package does by default too. That needs room in `buf` past the block, which
    /// [`ReedSolomon::split_buffer_len`] reports; without that room the shards stay back to back.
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

        let per_shard = per_shard(block_len, self.data_shards);
        let back_to_back = self.total_shards() * per_shard;
        if buf.len() < back_to_back {
            return Err(Error::BufferTooSmall);
        }
        // The parity shards move apart only where the buffer has the room for the padding. A gap
        // of 0 lays every shard back to back.
        let padding = stride_gap(per_shard, self.parity_shards);
        let gap = if back_to_back + self.parity_shards * padding <= buf.len() {
            padding
        } else {
            0
        };

        // The block ends in the middle of the last data shard. The rest of that shard and all of
        // the parity shards are bytes this call writes.
        let last_data = self.data_shards * per_shard;
        buf[block_len..last_data].fill(0);
        let (data_region, tail) = buf.split_at_mut(last_data);
        let mut shards: Vec<&mut [u8]> = data_region.chunks_mut(per_shard).collect();
        for chunk in tail[gap..]
            .chunks_mut(per_shard + gap)
            .take(self.parity_shards)
        {
            let parity_shard = &mut chunk[..per_shard];
            parity_shard.fill(0);
            shards.push(parity_shard);
        }
        Ok(shards)
    }

    /// Copies the data shards of `shards` to the front of `dst`, up to `out_size` bytes, and returns
    /// how many bytes it wrote. This is the inverse of [`ReedSolomon::split`].
    ///
    /// # Errors
    ///
    /// - [`Error::TooFewShards`] when `shards` holds fewer than the data shards of the shape.
    /// - [`Error::BufferTooSmall`] when `dst` is shorter than `out_size`.
    /// - [`Error::ShortData`] when the data shards together hold fewer than `out_size` bytes, which
    ///   is what a missing data shard leaves out. [`ReedSolomon::reconstruct_data`] fills such a
    ///   shard in.
    pub fn join(&self, dst: &mut [u8], shards: &[&[u8]], out_size: usize) -> Result<usize, Error> {
        if shards.len() < self.data_shards {
            return Err(Error::TooFewShards);
        }
        if dst.len() < out_size {
            return Err(Error::BufferTooSmall);
        }
        let data = &shards[..self.data_shards];
        // The sum saturates, because several shards may be views of one large buffer.
        let available = data
            .iter()
            .map(|shard| shard.len())
            .fold(0, usize::saturating_add);
        if available < out_size {
            return Err(Error::ShortData);
        }

        let mut offset = 0;
        for shard in data {
            if offset == out_size {
                break;
            }
            let take = shard.len().min(out_size - offset);
            dst[offset..offset + take].copy_from_slice(&shard[..take]);
            offset += take;
        }
        Ok(out_size)
    }
}

/// The bytes one shard of a block holds when `data_shards` shards must carry `block_len` bytes.
fn per_shard(block_len: usize, data_shards: usize) -> usize {
    block_len.div_ceil(data_shards)
}

/// The padding in front of each parity shard, for a block whose shards are `stride` bytes long. It
/// is 0 where no padding is worth having.
///
/// Shards that follow each other in one buffer are `stride` bytes apart. A stride that is a multiple
/// of the page size therefore starts every shard at the same offset inside a page. Those shards
/// compete for the same cache sets of every level. That costs more than the padding does, so the
/// parity shards move apart. A block without parity shards has nothing to move. Shards smaller
/// than [`MIN_PADDED`] fit in the small caches together. Both keep their layout.
fn stride_gap(stride: usize, parity_shards: usize) -> usize {
    if parity_shards == 0 || stride < MIN_PADDED || stride % PAGE_SIZE != 0 {
        return 0;
    }
    SHARD_PAD
}

/// Reports whether a shard of a reconstruct call holds bytes. A `None` shard and an empty one both
/// mean a shard the reader lost.
fn is_present(shard: &Option<Vec<u8>>) -> bool {
    shard.as_ref().is_some_and(|vec| !vec.is_empty())
}

/// The one shard length of an encode or a verify call, which is the length of the first shard in the
/// list that holds a byte.
///
/// # Errors
///
/// [`Error::NoShardData`] when every shard is empty, and [`Error::ShardSizeMismatch`] when a shard
/// has another length than that first one.
fn check_shards<Shard: AsRef<[u8]>>(shards: &[Shard]) -> Result<usize, Error> {
    let size = shards
        .iter()
        .map(|shard| shard.as_ref().len())
        .find(|&len| len != 0)
        .ok_or(Error::NoShardData)?;
    for shard in shards {
        if shard.as_ref().len() != size {
            return Err(Error::ShardSizeMismatch);
        }
    }
    Ok(size)
}
