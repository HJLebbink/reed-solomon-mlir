//! The options of a codec. They match those of `New` in the Go package.

use crate::machine::MachineKernel;
use crate::{Kernel, MatrixKind};

/// The codec that a shape gets.
///
/// A Leopard codec uses a fast Fourier transform instead of a matrix. It takes up to 65536 shards, writes other parity
/// bytes than the matrix codec, and needs shards with a multiple of 64 bytes.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum CodecKind {
    /// The matrix codec up to 256 shards, and the Leopard codec of GF(2^16) above.
    #[default]
    Auto,
    /// The Leopard codec of GF(2^8) up to 256 shards, and that of GF(2^16) above. The two write different parity bytes.
    /// In Go, this is `WithLeopardGF`.
    Leopard,
    /// The Leopard codec of GF(2^16), whatever the count of shards. In Go, this is `WithLeopardGF16`.
    Leopard16,
}

/// Options for [`ReedSolomon::with_options`] and [`StreamEncoder::new`]. Every method replaces one choice.
///
/// ```
/// use reed_solomon_mlir::{MatrixKind, Options};
///
/// let options = Options::new().matrix(MatrixKind::Cauchy).max_threads(4);
/// ```
///
/// [`ReedSolomon::with_options`]: crate::ReedSolomon::with_options
/// [`StreamEncoder::new`]: crate::StreamEncoder::new
#[derive(Debug, Clone)]
pub struct Options {
    pub(crate) codec: CodecKind,
    pub(crate) matrix: MatrixKind,
    pub(crate) custom_matrix: Option<Vec<Vec<u8>>>,
    pub(crate) fast_one_parity: bool,
    pub(crate) spaced_shards: bool,
    pub(crate) inversion_cache: bool,
    pub(crate) max_threads: usize,
    /// 0 means that the caller named none.
    pub(crate) min_split_size: usize,
    /// 0 means that the caller named none.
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
    /// The defaults: the default matrix of the Go package, the fastest kernels of the CPU, a cache for rebuilds, and
    /// one thread per call.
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

    /// Chooses the codec. It has no effect without parity shards.
    pub fn codec(mut self, kind: CodecKind) -> Self {
        self.codec = kind;
        self
    }

    /// Chooses the coding matrix. Encoder and decoder must use the same one, because it decides the parity bytes. The
    /// Leopard codecs have no matrix.
    pub fn matrix(mut self, kind: MatrixKind) -> Self {
        self.matrix = kind;
        self
    }

    /// Takes the parity rows from the caller: one row per parity shard, and in it one coefficient per data shard. They
    /// win over [`Options::matrix`] and [`Options::fast_one_parity`]. Extra rows and coefficients are ignored.
    ///
    /// Building a codec fails with [`Error::CustomMatrixTooSmall`] when a row or a coefficient is missing. Nothing
    /// checks that the matrix can repair every loss. Where it cannot, a rebuild fails with [`Error::SingularMatrix`].
    ///
    /// [`Error::CustomMatrixTooSmall`]: crate::Error::CustomMatrixTooSmall
    /// [`Error::SingularMatrix`]: crate::Error::SingularMatrix
    pub fn custom_matrix(mut self, rows: Vec<Vec<u8>>) -> Self {
        self.custom_matrix = Some(rows);
        self
    }

    /// Makes the parity shard the XOR of the data shards when the shape has exactly one. It has no effect on other
    /// shapes.
    pub fn fast_one_parity(mut self, enabled: bool) -> Self {
        self.fast_one_parity = enabled;
        self
    }

    /// Makes [`ReedSolomon::split`] put a gap in front of every shard, not only in front of the parity shards. The gaps
    /// keep shards whose length is a multiple of 4096 bytes from competing for the same cache sets, but `split` must
    /// then copy the data shards. The option is off by default.
    ///
    /// [`ReedSolomon::split`]: crate::ReedSolomon::split
    pub fn spaced_shards(mut self, enabled: bool) -> Self {
        self.spaced_shards = enabled;
        self
    }

    /// Decides whether a codec keeps what it computed for a rebuild. The next rebuild after the same loss is then
    /// faster. The cache is on by default.
    pub fn inversion_cache(mut self, enabled: bool) -> Self {
        self.inversion_cache = enabled;
        self
    }

    /// Lets one call use up to `count` threads, or one per core with 0. The default is 1.
    ///
    /// A thread is started for the call and ends with it. That takes longer than coding a small block, so each thread
    /// gets at least 4 MiB of the block, unless [`Options::min_split_size`] is set. A program that codes many blocks at
    /// once is faster with one thread per block.
    ///
    /// The Leopard codecs always use one thread.
    pub fn max_threads(mut self, count: usize) -> Self {
        self.max_threads = if count == 0 {
            std::thread::available_parallelism().map_or(1, usize::from)
        } else {
            count
        };
        self
    }

    /// Sets the least count of bytes per shard that one thread codes. A count of 0 is ignored.
    pub fn min_split_size(mut self, bytes: usize) -> Self {
        if bytes > 0 {
            self.min_split_size = bytes;
        }
        self
    }

    /// Sets how many bytes of every shard a [`StreamEncoder`] holds in memory at a time. The default, also for 0, is 4
    /// MiB.
    ///
    /// [`StreamEncoder`]: crate::StreamEncoder
    pub fn stream_block_size(mut self, bytes: usize) -> Self {
        self.stream_block_size = bytes;
        self
    }

    /// Makes a [`StreamEncoder`] read all shards at the same time, one thread each. That helps when the shards are on
    /// different disks or connections.
    ///
    /// [`StreamEncoder`]: crate::StreamEncoder
    pub fn concurrent_stream_reads(mut self, enabled: bool) -> Self {
        self.concurrent_reads = enabled;
        self
    }

    /// Makes a [`StreamEncoder`] write all shards at the same time, one thread each.
    ///
    /// [`StreamEncoder`]: crate::StreamEncoder
    pub fn concurrent_stream_writes(mut self, enabled: bool) -> Self {
        self.concurrent_writes = enabled;
        self
    }

    /// Allows or forbids AVX2. Every kernel for x86-64 needs it, so `false` leaves only the Rust code.
    ///
    /// This and the options below exist for tests and benchmarks, or to avoid a CPU problem. All are on by default.
    /// `true` never makes a codec run an instruction that the CPU lacks, and an option for another architecture does
    /// nothing.
    pub fn avx2(self, enabled: bool) -> Self {
        self.isa(IsaSet::AVX2, enabled)
    }

    /// Allows or forbids AVX-512, also together with GFNI.
    pub fn avx512(self, enabled: bool) -> Self {
        self.isa(IsaSet::AVX512, enabled)
    }

    /// Allows or forbids GFNI on 512-bit registers. [`Options::avx_gfni`] does the same for 256-bit registers.
    pub fn gfni(self, enabled: bool) -> Self {
        self.isa(IsaSet::GFNI512, enabled)
    }

    /// Allows or forbids GFNI on 256-bit registers.
    pub fn avx_gfni(self, enabled: bool) -> Self {
        self.isa(IsaSet::GFNI256, enabled)
    }

    /// Allows or forbids NEON. Every kernel for arm64 needs it, so `false` leaves only the Rust code.
    pub fn neon(self, enabled: bool) -> Self {
        self.isa(IsaSet::NEON, enabled)
    }

    /// Allows or forbids SVE. The SVE kernels run only on a CPU with registers of 256 bits.
    pub fn sve(self, enabled: bool) -> Self {
        self.isa(IsaSet::SVE, enabled)
    }

    /// The kernel that a codec with these options runs, for a caller that multiplies buffers of its own.
    ///
    /// ```
    /// use reed_solomon_mlir::{gf256, Options};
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

/// A set of instruction sets, one bit each: those that the CPU has, that a table needs, or that the options forbid.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IsaSet(u8);

#[allow(dead_code)] // Each architecture uses only its own.
impl IsaSet {
    pub(crate) const AVX2: Self = Self(1);
    pub(crate) const AVX512: Self = Self(1 << 1);
    pub(crate) const GFNI512: Self = Self(1 << 2);
    pub(crate) const GFNI256: Self = Self(1 << 3);
    pub(crate) const NEON: Self = Self(1 << 4);
    /// Only with registers of 256 bits.
    pub(crate) const SVE: Self = Self(1 << 5);
    /// The instruction that XORs three registers. No option names it.
    pub(crate) const SHA3: Self = Self(1 << 6);

    pub(crate) const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub(crate) const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    pub(crate) const fn holds(self, other: Self) -> bool {
        self.without(other).0 | other.0 == self.0
    }
}

impl<const N: usize> From<[(bool, IsaSet); N]> for IsaSet {
    fn from(sets: [(bool, IsaSet); N]) -> Self {
        let held = sets.into_iter().filter(|(holds, _)| *holds);
        held.fold(Self::default(), |all, (_, set)| all.with(set))
    }
}
