//! Calls the generated kernels that only the Leopard codecs use. Every method codes whole passes and returns the count
//! of bytes it coded. `leopard::kernel` codes the rest.

// Only this module and `machine` call machine code. Every `unsafe` block says why its call is sound.
#![allow(unsafe_code)]

use crate::constant::Form;
use crate::machine::{KernelSet, kernel_type, multiply_one, sets};
use crate::options::IsaSet;

kernel_type! {
    /// Adds `input` to `output`.
    pub(crate) AddFn(output: *mut u8, input: *const u8, bytes: usize)
}
kernel_type! {
    /// A butterfly changes both buffers. A multiply writes `x` and only reads `y`.
    pub(crate) PairFn(x: *mut u8, y: *mut u8, constant: *const u64, bytes: usize)
}
kernel_type! {
    /// A butterfly of four buffers. Each entry has the size of a Go slice, and the kernel reads only the pointer in
    /// front.
    pub(crate) FourFn(buffers: *const [*mut u8; 3], constants: *const u64, bytes: usize)
}

/// The kernels of one [`crate::machine::KernelSet`] for the Leopard codecs.
pub(crate) struct LeopardKernels {
    /// The pass.
    pub bytes: usize,
    /// The pass of the kernel, and the kernel.
    pub add: (usize, AddFn),
    pub gf8: FieldKernels,
    pub gf16: FieldKernels,
}

/// The kernels for one field.
pub(crate) struct FieldKernels {
    pub ifft: PairFn,
    pub fft: PairFn,
    /// `None` where two butterflies of two buffers are faster.
    pub four: Option<Fours>,
    /// The kernel that overwrites its output, and the one that adds to it. `None` means that the 1x1 kernels of the
    /// matrix codec do this work, which is possible in GF(2^8).
    pub multiply: Option<[PairFn; 2]>,
}

/// The butterflies of four buffers. Those with `no12` in the name are for a group whose first two constants are 0.
pub(crate) struct Fours {
    pub ifft: FourFn,
    pub ifft_no12: FourFn,
    pub fft: FourFn,
    pub fft_no12: FourFn,
}

/// The kernels of one set for one field. Only [`LeoKernels::allowed`] makes a value, so the CPU can run what the value
/// holds.
#[derive(Clone, Copy)]
pub(crate) struct LeoKernels {
    set: &'static KernelSet,
    leopard: &'static LeopardKernels,
    field: &'static FieldKernels,
    /// The words per constant. A constant is one multiply for each pair of a byte of the element and a byte of the
    /// product.
    words: usize,
}

/// The words of the largest constant: four multiplies, each with two tables of 16 bytes.
const MOST_WORDS: usize = 16;

impl LeoKernels {
    /// The kernels for this CPU without the instruction sets `isa_off`, the fastest first. `element_bytes` is 1 or 2.
    pub(crate) fn allowed(
        element_bytes: usize,
        isa_off: IsaSet,
    ) -> impl Iterator<Item = LeoKernels> {
        sets(isa_off).filter_map(move |set| {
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

    /// The pass.
    pub(crate) fn bytes(self) -> usize {
        self.leopard.bytes
    }

    /// How each multiply of a constant is written.
    pub(crate) fn form(self) -> Form {
        form(self.set)
    }

    /// The words per constant.
    pub(crate) fn words(self) -> usize {
        self.words
    }

    /// The bytes of the whole passes that fit both buffers.
    fn whole(pass: usize, x: &[u8], y: &[u8]) -> usize {
        let bytes = x.len().min(y.len());
        bytes - bytes % pass
    }

    /// Adds `input` to `output`.
    pub(crate) fn add(self, output: &mut [u8], input: &[u8]) -> usize {
        let (pass, kernel) = self.leopard.add;
        let whole = Self::whole(pass, output, input);
        if whole != 0 {
            // SAFETY: both buffers hold at least `whole` bytes. The rest is as in `run`.
            unsafe { kernel(output.as_mut_ptr(), input.as_ptr(), whole) }
        }
        whole
    }

    /// A butterfly of the inverse transform: `y ^= x`, then `x ^= y * constant`.
    pub(crate) fn inverse(self, x: &mut [u8], y: &mut [u8], constant: &[u64]) -> usize {
        self.butterfly(self.field.ifft, x, y, constant)
    }

    /// A butterfly of the forward transform: `x ^= y * constant`, then `y ^= x`.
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

    /// Multiplies `input` by `constant`. With `clear` it overwrites `output`, and without it adds.
    pub(crate) fn multiply(
        self,
        output: &mut [u8],
        input: &[u8],
        constant: &[u64],
        clear: bool,
    ) -> usize {
        let Some([write, add]) = self.field.multiply else {
            // These kernels expect each table twice, once per 16 bytes of their vector.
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

    /// # Safety
    ///
    /// - `kernel` is a kernel of this set, and `whole` is a multiple of its pass.
    /// - `x` is valid for reads and writes of `whole` bytes. So is `y` for a butterfly. For a multiply, `y` is
    ///   valid for reads.
    /// - The two ranges do not overlap.
    unsafe fn run(self, kernel: PairFn, x: *mut u8, y: *mut u8, constant: &[u64], whole: usize) {
        assert_eq!(constant.len(), self.words, "the constant of another set");
        if whole != 0 {
            // SAFETY: the caller proved the conditions on the buffers, and the kernel touches no byte beyond `whole`.
            // `allowed` returned only sets that the CPU can run. `constant` holds the words that they read. `xtask
            // lower` checked that the kernel keeps to the convention of its type and calls nothing.
            unsafe { kernel(x, y, constant.as_ptr(), whole) }
        }
    }

    /// Runs two layers of a transform over four buffers. The constants belong to the first pair of buffers, to both
    /// pairs at twice the distance, and to the second pair. `None` is the constant 0.
    ///
    /// Only two cases have a kernel: no constant is 0, or the first two are. The skew tables hold no other case. The
    /// call returns 0 for one.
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
        // A kernel for a group with constants of 0 does not read their words.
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

/// How these kernels expect a multiply: with one copy of each table, where the kernels of the matrix codec expect one
/// per 16 bytes of their vector.
fn form(set: &KernelSet) -> Form {
    match set.form {
        Form::Matrix => Form::Matrix,
        Form::Nibbles(_) => Form::Nibbles(16),
    }
}
