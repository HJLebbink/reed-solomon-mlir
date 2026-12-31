//! The choices a caller makes for a codec, which the options of `New` are in the Go package.

use crate::machine::MachineKernel;
use crate::{Kernel, MatrixKind};

/// Which codec codes the blocks of a shape.
///
/// A Leopard codec codes a block with a fast Fourier transform instead of a coding matrix. That lets
/// it reach past the 256 elements of the field of eight bits. The shards of its blocks hold a whole
/// count of 64 bytes, which [`ReedSolomon::shard_size_multiple`] reports.
///
/// [`ReedSolomon::shard_size_multiple`]: crate::ReedSolomon::shard_size_multiple
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum CodecKind {
    /// The matrix codec for a shape of 256 shards or fewer, and the Leopard codec of GF(2^16) above
    /// that.
    #[default]
    Auto,
    /// A Leopard codec at any shard count: the one of GF(2^8) for a shape of 256 shards or fewer, and
    /// the one of GF(2^16) above that. The Go option is `WithLeopardGF`.
    Leopard,
    /// The Leopard codec of GF(2^16) at any shard count. The Go option is `WithLeopardGF16`.
    Leopard16,
}

/// The choices of a codec. [`Options::new`] starts from the defaults, and every method replaces one
/// choice and hands the value back.
///
/// ```
/// use reedsolomon::{MatrixKind, Options};
///
/// let options = Options::new().matrix(MatrixKind::Cauchy).max_threads(4);
/// ```
#[derive(Debug, Clone)]
pub struct Options {
    pub(crate) codec: CodecKind,
    pub(crate) matrix: MatrixKind,
    pub(crate) custom_matrix: Option<Vec<Vec<u8>>>,
    pub(crate) fast_one_parity: bool,
    pub(crate) spaced_shards: bool,
    pub(crate) inversion_cache: bool,
    pub(crate) max_threads: usize,
    /// The bytes [`Options::min_split_size`] named, or 0.
    pub(crate) min_split_size: usize,
    /// The bytes [`Options::stream_block_size`] named, or 0.
    pub(crate) stream_block_size: usize,
    pub(crate) concurrent_reads: bool,
    pub(crate) concurrent_writes: bool,
    pub(crate) isa_off: IsaSet,
}

impl Default for Options {
    fn default() -> Self {
        Self::new()
    }
}

impl Options {
    /// The defaults: the matrix of the Go package, the kernels of the running CPU, a cache of inverted
    /// matrices, and one thread per call.
    pub fn new() -> Self {
        Self {
            codec: CodecKind::Auto,
            matrix: MatrixKind::Vandermonde,
            custom_matrix: None,
            fast_one_parity: false,
            spaced_shards: false,
            inversion_cache: true,
            max_threads: 1,
            min_split_size: 0,
            stream_block_size: 0,
            concurrent_reads: false,
            concurrent_writes: false,
            isa_off: IsaSet::default(),
        }
    }

    /// Chooses the codec that codes the blocks. A shape without parity shards has nothing to code and
    /// keeps the matrix codec.
    pub fn codec(mut self, kind: CodecKind) -> Self {
        self.codec = kind;
        self
    }

    /// Chooses the coding matrix, which decides the parity bytes. The Leopard codecs have no matrix and
    /// ignore it.
    pub fn matrix(mut self, kind: MatrixKind) -> Self {
        self.matrix = kind;
        self
    }

    /// Codes with parity rows of the caller, counted from the head of `rows`, with the identity above
    /// them. The rows decide over [`Options::matrix`] and [`Options::fast_one_parity`].
    ///
    /// A codec refuses rows that are fewer than its parity shards or shorter than its data shards, with
    /// [`Error::CustomMatrixTooSmall`]. Rows of the caller may not determine every block, and a rebuild
    /// then answers [`Error::SingularMatrix`].
    ///
    /// [`Error::CustomMatrixTooSmall`]: crate::Error::CustomMatrixTooSmall
    /// [`Error::SingularMatrix`]: crate::Error::SingularMatrix
    pub fn custom_matrix(mut self, rows: Vec<Vec<u8>>) -> Self {
        self.custom_matrix = Some(rows);
        self
    }

    /// Makes the parity shard of a shape with one parity shard the binary exclusive-or of its data
    /// shards. A shape with more parity shards keeps its matrix.
    pub fn fast_one_parity(mut self, enabled: bool) -> Self {
        self.fast_one_parity = enabled;
        self
    }

    /// Lets [`ReedSolomon::split`] lay every shard of a block apart, which copies the data shards above
    /// the first one. The default moves only the parity shards, which copies nothing.
    ///
    /// [`ReedSolomon::split`]: crate::ReedSolomon::split
    pub fn spaced_shards(mut self, enabled: bool) -> Self {
        self.spaced_shards = enabled;
        self
    }

    /// Keeps what a rebuild computed for its pattern of lost shards, so the next rebuild of that pattern
    /// skips the work. The cache is on by default.
    pub fn inversion_cache(mut self, enabled: bool) -> Self {
        self.inversion_cache = enabled;
        self
    }

    /// Lets one call share its bytes out over at most `count` threads, or over one per core with a count
    /// of 0. The default is one thread, the thread of the caller.
    ///
    /// A call starts its threads and joins them before it returns. That costs more than the coding of a
    /// small block, so each thread gets at least 4 MiB of the block. [`Options::min_split_size`] names
    /// another minimum. A caller that codes many blocks at once is faster with one thread per block.
    ///
    /// The Leopard codecs run on the thread of the caller.
    pub fn max_threads(mut self, count: usize) -> Self {
        self.max_threads = if count == 0 {
            std::thread::available_parallelism().map_or(1, usize::from)
        } else {
            count
        };
        self
    }

    /// Gives every thread at least `bytes` bytes of each shard, in place of the minimum of
    /// [`Options::max_threads`]. A count of 0 is ignored.
    pub fn min_split_size(mut self, bytes: usize) -> Self {
        if bytes > 0 {
            self.min_split_size = bytes;
        }
        self
    }

    /// Makes a [`StreamEncoder`] read and write `bytes` bytes of every shard at a time. A count of 0
    /// asks for the default of 4 MiB.
    ///
    /// [`StreamEncoder`]: crate::StreamEncoder
    pub fn stream_block_size(mut self, bytes: usize) -> Self {
        self.stream_block_size = bytes;
        self
    }

    /// Makes a [`StreamEncoder`] read the shards of a round with one thread each.
    ///
    /// [`StreamEncoder`]: crate::StreamEncoder
    pub fn concurrent_stream_reads(mut self, enabled: bool) -> Self {
        self.concurrent_reads = enabled;
        self
    }

    /// Makes a [`StreamEncoder`] write the shards of a round with one thread each.
    ///
    /// [`StreamEncoder`]: crate::StreamEncoder
    pub fn concurrent_stream_writes(mut self, enabled: bool) -> Self {
        self.concurrent_writes = enabled;
        self
    }

    /// Allows the AVX2 instructions of x86-64. Every generated kernel of that architecture needs them,
    /// so `false` leaves the portable kernel.
    ///
    /// Each option that names an instruction set allows it by default. `true` never runs an instruction
    /// that the CPU lacks, and an option of another architecture changes nothing.
    pub fn avx2(self, enabled: bool) -> Self {
        self.isa(IsaSet::AVX2, enabled)
    }

    /// Allows the AVX-512 instructions of x86-64, which both tables of 512-bit registers need.
    pub fn avx512(self, enabled: bool) -> Self {
        self.isa(IsaSet::AVX512, enabled)
    }

    /// Allows GFNI on the 512-bit registers of x86-64.
    pub fn gfni(self, enabled: bool) -> Self {
        self.isa(IsaSet::GFNI512, enabled)
    }

    /// Allows GFNI on the 256-bit registers of x86-64.
    pub fn avx_gfni(self, enabled: bool) -> Self {
        self.isa(IsaSet::GFNI256, enabled)
    }

    /// Allows the NEON instructions of arm64. Every generated kernel of that architecture needs them, so
    /// `false` leaves the portable kernel.
    pub fn neon(self, enabled: bool) -> Self {
        self.isa(IsaSet::NEON, enabled)
    }

    /// Allows the SVE instructions of arm64, which run on a CPU with registers of 256 bits.
    pub fn sve(self, enabled: bool) -> Self {
        self.isa(IsaSet::SVE, enabled)
    }

    /// The kernel that these choices leave, for a caller that multiplies buffers of its own. The kernel
    /// runs the machine code of the fastest instruction set that the CPU has and that the options allow.
    ///
    /// ```
    /// use reedsolomon::{gf256, Options};
    ///
    /// let kernel = Options::new().kernel();
    /// let mut product = [0u8; 5];
    /// kernel.code(&[7], &[b"block"], &mut [&mut product], true);
    /// assert_eq!(product[0], gf256::multiply(7, b'b'));
    /// ```
    pub fn kernel(&self) -> Box<dyn Kernel> {
        Box::new(MachineKernel::allowed(self.isa_off))
    }

    fn isa(mut self, set: IsaSet, enabled: bool) -> Self {
        if enabled {
            self.isa_off.0 &= !set.0;
        } else {
            self.isa_off.0 |= set.0;
        }
        self
    }
}

/// A set of instruction sets. [`Options`] holds the ones a caller took away, a table of kernels names the ones it needs,
/// and `cpu` of the module of an architecture answers the ones of the CPU.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IsaSet(u8);

#[allow(dead_code)] // A build names only the instruction sets of its own architecture.
impl IsaSet {
    pub(crate) const AVX2: Self = Self(1);
    pub(crate) const AVX512: Self = Self(1 << 1);
    pub(crate) const GFNI512: Self = Self(1 << 2);
    pub(crate) const GFNI256: Self = Self(1 << 3);
    pub(crate) const NEON: Self = Self(1 << 4);
    /// SVE with registers of 256 bits.
    pub(crate) const SVE: Self = Self(1 << 5);
    /// The ternary XOR of arm64. No option names it.
    pub(crate) const SHA3: Self = Self(1 << 6);

    /// The sets of `self` and of `other` together.
    pub(crate) const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// The sets of `self` that `other` does not hold.
    pub(crate) const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Whether `self` holds every set of `other`.
    pub(crate) const fn holds(self, other: Self) -> bool {
        self.without(other).0 | other.0 == self.0
    }
}

/// The sets whose condition holds.
impl<const N: usize> From<[(bool, IsaSet); N]> for IsaSet {
    fn from(sets: [(bool, IsaSet); N]) -> Self {
        let held = sets.into_iter().filter(|(holds, _)| *holds);
        held.fold(Self::default(), |all, (_, set)| all.with(set))
    }
}
