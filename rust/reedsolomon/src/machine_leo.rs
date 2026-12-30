//! The calls of the generated kernels that only the Leopard codecs run.
//!
//! [`LeoKernels`] holds the kernels of one set for one field. Every call codes the whole passes that its buffers
//! hold and answers the bytes of those passes. `leopard::kernel` codes the bytes behind them.

// This module calls the generated machine code, so it allows the `unsafe` the crate denies. Every `unsafe` block
// names the invariant its call rests on.
#![allow(unsafe_code)]

use crate::constant::Form;
use crate::machine::{KernelSet, kernel_type, multiply_one, sets};
use crate::options::IsaSet;

kernel_type! {
    /// A kernel that adds the second buffer into the first one.
    pub(crate) AddFn(output: *mut u8, input: *const u8, bytes: usize)
}
kernel_type! {
    /// A kernel of two buffers. A butterfly writes both, and a multiply writes `x` and only reads `y`.
    pub(crate) PairFn(x: *mut u8, y: *mut u8, constant: *const u64, bytes: usize)
}
kernel_type! {
    /// A butterfly of four buffers. One entry of the list is as wide as a slice header of Go and starts with the
    /// pointer of its buffer, the one word the kernel reads.
    pub(crate) FourFn(buffers: *const [*mut u8; 3], constants: *const u64, bytes: usize)
}

/// The kernels of one target for the Leopard codecs.
pub(crate) struct LeopardKernels {
    /// The bytes one pass of a kernel of a field covers in each buffer.
    pub bytes: usize,
    /// The kernel that adds two buffers, behind the bytes of its own pass.
    pub add: (usize, AddFn),
    pub gf8: FieldKernels,
    pub gf16: FieldKernels,
}

/// The kernels of one target for one field.
pub(crate) struct FieldKernels {
    pub ifft: PairFn,
    pub fft: PairFn,
    /// `None` where the butterflies of two buffers run faster on the target.
    pub four: Option<Fours>,
    /// The kernel that writes the products of a buffer, and the one that adds them. `None` stands for the kernel
    /// pair 1x1 of the dispatch table, which multiplies in GF(2^8).
    pub multiply: Option<[PairFn; 2]>,
}

/// The butterflies of four buffers. Those of the `no12` fields leave out the multiplies by the first and the second
/// constant of a group.
pub(crate) struct Fours {
    pub ifft: FourFn,
    pub ifft_no12: FourFn,
    pub fft: FourFn,
    pub fft_no12: FourFn,
}

/// The kernels of one set for the field of one codec. [`LeoKernels::allowed`] is the one way to get a value, so the
/// CPU can run every set that a value holds.
#[derive(Clone, Copy)]
pub(crate) struct LeoKernels {
    set: &'static KernelSet,
    leopard: &'static LeopardKernels,
    field: &'static FieldKernels,
    /// The 64-bit words of one constant, which consists of a multiply per pair of bytes: from each byte of an
    /// element into each byte of the product.
    words: usize,
}

/// The words of the widest constant: four multiplies of two nibble tables.
const MOST_WORDS: usize = 16;

impl LeoKernels {
    /// The kernels of every set that the CPU runs and that needs no instruction set of `isa_off`, in the order of
    /// preference. An element of the field takes `element_bytes` bytes, which is 1 or 2.
    pub(crate) fn allowed(
        element_bytes: usize,
        isa_off: IsaSet,
    ) -> impl Iterator<Item = LeoKernels> {
        sets(0, isa_off).filter_map(move |set| {
            let leopard = set.leopard.as_ref()?;
            let field = match element_bytes {
                1 => &leopard.gf8,
                _ => &leopard.gf16,
            };
            let words = element_bytes * element_bytes * form(set).words();
            Some(Self {
                set,
                leopard,
                field,
                words,
            })
        })
    }

    pub(crate) fn name(self) -> &'static str {
        self.set.name
    }

    /// The bytes one pass covers in each buffer.
    pub(crate) fn bytes(self) -> usize {
        self.leopard.bytes
    }

    /// The form of the multiplies that one constant consists of.
    pub(crate) fn form(self) -> Form {
        form(self.set)
    }

    /// The words of one constant.
    pub(crate) fn words(self) -> usize {
        self.words
    }

    /// The largest multiple of `pass` that both buffers hold.
    fn whole(pass: usize, x: &[u8], y: &[u8]) -> usize {
        let bytes = x.len().min(y.len());
        bytes - bytes % pass
    }

    /// Adds `input` into `output`.
    pub(crate) fn add(self, output: &mut [u8], input: &[u8]) -> usize {
        let (pass, kernel) = self.leopard.add;
        let whole = Self::whole(pass, output, input);
        if whole != 0 {
            // SAFETY: both buffers hold at least `whole` bytes. The rest is as in `run`.
            unsafe { kernel(output.as_mut_ptr(), input.as_ptr(), whole) }
        }
        whole
    }

    /// The butterfly of the inverse transform: `y ^= x`, then `x ^= y * constant`.
    pub(crate) fn inverse(self, x: &mut [u8], y: &mut [u8], constant: &[u64]) -> usize {
        self.butterfly(self.field.ifft, x, y, constant)
    }

    /// The butterfly of the forward transform: `x ^= y * constant`, then `y ^= x`.
    pub(crate) fn forward(self, x: &mut [u8], y: &mut [u8], constant: &[u64]) -> usize {
        self.butterfly(self.field.fft, x, y, constant)
    }

    fn butterfly(self, kernel: PairFn, x: &mut [u8], y: &mut [u8], constant: &[u64]) -> usize {
        let whole = Self::whole(self.bytes(), x, y);
        // SAFETY: both buffers are valid for reads and writes of `whole` bytes, and they do not overlap. The
        // kernel is a butterfly of this set.
        unsafe { self.run(kernel, x.as_mut_ptr(), y.as_mut_ptr(), constant, whole) }
        whole
    }

    /// Writes the products of `input` over `output`, or adds them into `output` where `clear` is false.
    pub(crate) fn multiply(
        self,
        output: &mut [u8],
        input: &[u8],
        constant: &[u64],
        clear: bool,
    ) -> usize {
        let Some([write, add]) = self.field.multiply else {
            // The kernel pair reads each nibble table twice, one copy per 16 bytes of its vector.
            return match *constant {
                [a, b, c, d] => {
                    multiply_one(self.set, &[a, b, a, b, c, d, c, d], input, output, clear)
                }
                _ => multiply_one(self.set, constant, input, output, clear),
            };
        };
        let whole = Self::whole(self.bytes(), output, input);
        let kernel = if clear { write } else { add };
        let input = input.as_ptr().cast_mut();
        // SAFETY: `output` is valid for reads and writes of `whole` bytes and `input` for reads, and the two do not
        // overlap. The kernel is a multiply of this set, which only reads its second buffer.
        unsafe { self.run(kernel, output.as_mut_ptr(), input, constant, whole) }
        whole
    }

    /// Runs a kernel of two buffers over `whole` bytes, which are whole passes.
    ///
    /// # Safety
    ///
    /// - `kernel` is a kernel of this set.
    /// - `x` is valid for reads and writes of `whole` bytes. `y` is too, where the kernel is a butterfly. Where it
    ///   is a multiply, `y` is valid for reads.
    /// - The two ranges do not overlap.
    unsafe fn run(self, kernel: PairFn, x: *mut u8, y: *mut u8, constant: &[u64], whole: usize) {
        assert_eq!(constant.len(), self.words, "the constant of another set");
        if whole != 0 {
            // SAFETY: the caller proved the conditions on the buffers, and the kernel touches no byte at or above
            // `whole`. `allowed` gave the set, so the CPU runs its kernels. `constant` holds the words that they
            // read. The kernel follows the convention its type names, opens its own frame, and calls nothing,
            // which `xtask lower` checked.
            unsafe { kernel(x, y, constant.as_ptr(), whole) }
        }
    }

    /// The butterflies of a group of four buffers of one length, two layers in one pass. The constants belong to the
    /// first pair of buffers, to both pairs at twice the distance, and to the second pair. `None` is the element 0.
    ///
    /// The call codes no byte where no kernel covers the mix of constants. The skew tables of the transforms hold
    /// two mixes: all three constants, or only the last one.
    pub(crate) fn group(
        self,
        buffers: &mut [&mut [u8]; 4],
        constants: [Option<&[u64]>; 3],
        inverse: bool,
    ) -> usize {
        let Some(four) = &self.field.four else {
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
        for (block, constant) in words.chunks_exact_mut(self.words).zip(constants) {
            if let Some(constant) = constant {
                block.copy_from_slice(constant);
            }
        }
        let [a, b, c, d] = &*buffers;
        let whole = Self::whole(self.bytes(), a, b).min(Self::whole(self.bytes(), c, d));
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

/// The form in which the Leopard kernels of a set read a multiply. The rows of the set repeat a nibble table over
/// their vector, and these kernels read one copy of 16 bytes.
fn form(set: &KernelSet) -> Form {
    match set.form {
        Form::Matrix => Form::Matrix,
        Form::Nibbles(_) => Form::Nibbles(16),
    }
}
