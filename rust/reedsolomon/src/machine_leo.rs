//! The calls of the generated kernels of the two Leopard codecs.
//!
//! A [`LeoKernels`] holds the kernels of one instruction set for one field. Every call codes the whole passes
//! that its buffers hold and answers the bytes of those passes. `leopard::kernel` codes the bytes below them.
//!
//! The modules `x86` and `neon` list the sets of their architecture. Every other target has none.

// This module calls the generated machine code, so it allows the `unsafe` the crate denies. Every `unsafe` block
// names the invariant its call rests on.
#![allow(unsafe_code)]

use crate::constant::{gfni_word, nibble_words};
use crate::options::IsaSet;

// The signatures of the kernels. Rust on Windows uses another convention for `extern "C"`, so the kernels of
// x86-64 name the System V convention outright.

/// A kernel of two buffers. A butterfly writes both, and a multiply writes `x` and only reads `y`.
#[cfg(target_arch = "x86_64")]
pub(crate) type PairFn =
    unsafe extern "sysv64" fn(x: *mut u8, y: *mut u8, constant: *const u64, bytes: usize);
#[cfg(not(target_arch = "x86_64"))]
pub(crate) type PairFn =
    unsafe extern "C" fn(x: *mut u8, y: *mut u8, constant: *const u64, bytes: usize);

/// A butterfly of four buffers. One entry of the list is as wide as a slice header of Go and starts with the
/// pointer of its buffer, the one word the kernel reads.
#[cfg(target_arch = "x86_64")]
pub(crate) type FourFn =
    unsafe extern "sysv64" fn(buffers: *const [*mut u8; 3], constants: *const u64, bytes: usize);
#[cfg(not(target_arch = "x86_64"))]
pub(crate) type FourFn =
    unsafe extern "C" fn(buffers: *const [*mut u8; 3], constants: *const u64, bytes: usize);

/// The form in which the kernels of a set read the multiply of one byte into one byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// The matrix of the affine transform of GFNI.
    Matrix,
    /// The two nibble tables of a byte shuffle.
    Nibbles,
}

impl Form {
    /// The 64-bit words of one such multiply.
    pub(crate) const fn words(self) -> usize {
        match self {
            Form::Matrix => 1,
            Form::Nibbles => 4,
        }
    }

    /// Writes the multiply that `product` answers byte by byte into `words`.
    pub(crate) fn fill(self, product: impl Fn(u8) -> u8, words: &mut [u64]) {
        match self {
            Form::Matrix => words[0] = gfni_word(product),
            Form::Nibbles => nibble_words(product, words),
        }
    }
}

/// The butterflies of four buffers of one set. Those of the `no12` fields leave out the multiplies by the first
/// and the second constant of a group.
pub(crate) struct Fours {
    pub(crate) ifft: FourFn,
    pub(crate) ifft_no12: FourFn,
    pub(crate) fft: FourFn,
    pub(crate) fft_no12: FourFn,
}

/// The kernel that writes the products of one buffer over another one.
pub(crate) enum Multiply {
    /// A kernel of the set.
    Own(PairFn),
    /// The kernel of the shape 1x1 of a dispatch table of the matrix codec, for GF(2^8). The arguments are the
    /// constant, the input and the output, and the answer is the bytes of the whole passes.
    Table(fn(&[u64], &[u8], &mut [u8]) -> usize),
}

/// The kernels of one instruction set for one field. [`LeoKernels::allowed`] is the one way a codec gets a set, so
/// the CPU can run every set a codec holds.
///
/// A constant stands in [`LeoKernels::words`] words: one multiply of [`Form`] for GF(2^8). For GF(2^16) it is four:
/// the low and the high byte of an element into the low byte of the product, and then into the high byte.
pub(crate) struct LeoKernels {
    pub(crate) name: &'static str,
    /// The bytes one pass of a kernel covers in each buffer.
    pub(crate) bytes: usize,
    /// The instruction sets the kernels are built with. A codec whose caller took one of them away skips the set.
    pub(crate) needs: IsaSet,
    /// Whether the CPU can run the kernels.
    pub(crate) ready: fn() -> bool,
    pub(crate) form: Form,
    /// The multiplies of [`Form`] that one constant consists of.
    pub(crate) parts: usize,
    pub(crate) ifft: PairFn,
    pub(crate) fft: PairFn,
    /// `None` where the butterflies of two buffers run faster on the instruction set.
    pub(crate) four: Option<Fours>,
    pub(crate) multiply: Multiply,
    /// The multiply that adds into its output, which only GF(2^16) has.
    pub(crate) multiply_add: Option<PairFn>,
}

impl std::fmt::Debug for LeoKernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name)
    }
}

impl LeoKernels {
    /// The first of `sets` that the CPU can run and that needs no instruction set of `isa_off`.
    pub(crate) fn allowed(sets: &'static [Self], isa_off: IsaSet) -> Option<&'static Self> {
        sets.iter()
            .find(|set| (set.ready)() && !set.needs.meets(isa_off))
    }

    /// The words of one constant.
    pub(crate) const fn words(&self) -> usize {
        self.parts * self.form.words()
    }

    /// The butterfly of the inverse transform: `y ^= x`, then `x ^= y * constant`.
    pub(crate) fn inverse(&self, x: &mut [u8], y: &mut [u8], constant: &[u64]) -> usize {
        self.pair(self.ifft, x, y, constant)
    }

    /// The butterfly of the forward transform: `x ^= y * constant`, then `y ^= x`.
    pub(crate) fn forward(&self, x: &mut [u8], y: &mut [u8], constant: &[u64]) -> usize {
        self.pair(self.fft, x, y, constant)
    }

    fn pair(&self, kernel: PairFn, x: &mut [u8], y: &mut [u8], constant: &[u64]) -> usize {
        let bytes = x.len().min(y.len());
        // SAFETY: both buffers are valid for reads and writes of `bytes` bytes, and they do not overlap. The
        // kernel is a kernel of this set.
        unsafe { self.run(kernel, x.as_mut_ptr(), y.as_mut_ptr(), constant, bytes) }
    }

    /// Writes the products of `input` over `output`.
    pub(crate) fn multiply(&self, output: &mut [u8], input: &[u8], constant: &[u64]) -> usize {
        match self.multiply {
            Multiply::Own(kernel) => self.products(kernel, output, input, constant),
            // Two nibble tables take four words. A kernel of the matrix codec reads each table once per 16
            // bytes of its vector, and these vectors hold 32 bytes.
            Multiply::Table(kernel) => match *constant {
                [a, b, c, d] => kernel(&[a, b, a, b, c, d, c, d], input, output),
                _ => kernel(constant, input, output),
            },
        }
    }

    /// Adds the products of `input` into `output`. A set without that kernel codes no byte.
    pub(crate) fn multiply_add(&self, output: &mut [u8], input: &[u8], constant: &[u64]) -> usize {
        self.multiply_add
            .map_or(0, |kernel| self.products(kernel, output, input, constant))
    }

    fn products(&self, kernel: PairFn, output: &mut [u8], input: &[u8], constant: &[u64]) -> usize {
        let bytes = output.len().min(input.len());
        let input = input.as_ptr().cast_mut();
        // SAFETY: as in `pair`. A multiply only reads its second buffer.
        unsafe { self.run(kernel, output.as_mut_ptr(), input, constant, bytes) }
    }

    /// Runs a kernel of two buffers over the whole passes of `bytes` bytes.
    ///
    /// # Safety
    ///
    /// - `kernel` is a kernel of this set.
    /// - `x` is valid for reads and writes of `bytes` bytes. `y` is too, where the kernel is a butterfly. Where it
    ///   is a multiply, `y` is valid for reads.
    /// - The two ranges do not overlap.
    unsafe fn run(
        &self,
        kernel: PairFn,
        x: *mut u8,
        y: *mut u8,
        constant: &[u64],
        bytes: usize,
    ) -> usize {
        assert_eq!(constant.len(), self.words(), "the constant of another set");
        let whole = bytes - bytes % self.bytes;
        if whole != 0 {
            // SAFETY: the caller proved the conditions on the buffers, and the kernel touches no byte at or above
            // `whole`. `allowed` gave the set, so the CPU runs its kernels. `constant` holds the words that they
            // read. The kernel follows the convention its type names, opens its own frame, and calls nothing,
            // which `xtask lower` checked.
            unsafe { kernel(x, y, constant.as_ptr(), whole) }
        }
        whole
    }

    /// The butterflies of a group of four buffers, two layers in one pass. The constants belong to the first pair
    /// of buffers, to both pairs at twice the distance, and to the second pair. `None` is the element 0.
    ///
    /// The call codes no byte where no kernel covers the mix of constants. The skew tables of the transforms hold
    /// two mixes: all three constants, or only the last one.
    pub(crate) fn group(
        &self,
        buffers: &mut [&mut [u8]; 4],
        constants: [Option<&[u64]>; 3],
        inverse: bool,
    ) -> usize {
        let Some(four) = &self.four else {
            return 0;
        };
        let kernel = match (constants, inverse) {
            ([Some(_), Some(_), Some(_)], true) => four.ifft,
            ([Some(_), Some(_), Some(_)], false) => four.fft,
            ([None, None, Some(_)], true) => four.ifft_no12,
            ([None, None, Some(_)], false) => four.fft_no12,
            _ => return 0,
        };
        // The three constants stand end to end. A kernel does not multiply with the zeros of an absent one.
        let mut words = [0; 3 * MOST_WORDS];
        for (block, constant) in words.chunks_exact_mut(self.words()).zip(constants) {
            if let Some(constant) = constant {
                block.copy_from_slice(constant);
            }
        }
        let bytes = buffers.iter().map(|buffer| buffer.len()).min().unwrap_or(0);
        let whole = bytes - bytes % self.bytes;
        if whole != 0 {
            let none = std::ptr::null_mut();
            let list = buffers
                .each_mut()
                .map(|buffer| [buffer.as_mut_ptr(), none, none]);
            // SAFETY: the four buffers are distinct slices of at least `whole` bytes, and the kernel touches no
            // byte above that count. `words` holds three constants of the width the kernel reads. The rest is as
            // in `run`.
            unsafe { kernel(list.as_ptr(), words.as_ptr(), whole) }
        }
        whole
    }
}

/// The words of the widest constant: four multiplies of two nibble tables.
const MOST_WORDS: usize = 16;

/// The sets of this architecture for GF(2^8) and for GF(2^16), each in the order of preference.
pub(crate) fn sets() -> [&'static [LeoKernels]; 2] {
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_pointer_width = "64",
        target_os = "linux"
    ))]
    {
        [&crate::neon::LEO8, &crate::neon::LEO16]
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_pointer_width = "64",
        any(target_os = "linux", target_os = "windows")
    ))]
    {
        [&crate::x86::LEO8, &crate::x86::LEO16]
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
        [&[], &[]]
    }
}
