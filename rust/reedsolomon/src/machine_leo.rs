//! Calls the generated kernels that only the Leopard codecs use.

// Only this module and `machine` call machine code. Every `unsafe` block says why its call is sound.
#![allow(unsafe_code)]

use crate::constant::Form;
use crate::leopard::UNIT;
use crate::machine::{KernelSet, SliceHeader, kernel_type, multiply_one, sets};
use crate::options::IsaSet;
use std::marker::PhantomData;

kernel_type! {
    /// Adds `input` to `output`.
    pub(crate) AddFn(output: *mut u8, input: *const u8, bytes: usize)
}
kernel_type! {
    /// Multiplies `input` by a constant into `output`.
    pub(crate) MultiplyFn(constant: *const u64, input: *const u8, output: *mut u8, bytes: usize)
}
kernel_type! {
    /// Runs one or two layers of a transform over one block of buffers. The buffers of a butterfly are `stride` entries
    /// apart. It reads them from `from`, writes them to `to`, and changes no list. The two lists may be the same.
    pub(crate) LayerFn(
        to: *const SliceHeader,
        from: *const SliceHeader,
        stride: usize,
        bytes: usize,
        constants: *const u64,
    )
}

/// The kernels of one [`crate::machine::KernelSet`] for the Leopard codecs.
pub(crate) struct LeopardKernels {
    /// The pass of the kernel, and the kernel.
    pub add: (usize, AddFn),
    pub gf8: FieldKernels,
    pub gf16: FieldKernels,
}

/// The kernels for one field. All take any multiple of [`UNIT`] bytes above 0.
pub(crate) struct FieldKernels {
    /// Two layers of a transform, by [`Butterfly`], and then one layer of `Inverse` and one of `Forward`.
    pub layers: [LayerFn; 5],
    /// Two layers of `Inverse` and of `Forward` for a block whose first two constants are 0. `None` means that such
    /// kernels would not be faster.
    pub zero: Option<[LayerFn; 2]>,
    /// The kernel that overwrites its output, and the one that adds to it. `None` means that the 1x1 kernels of the
    /// matrix codec do this work, which is possible in GF(2^8).
    pub multiply: Option<[MultiplyFn; 2]>,
}

/// The butterflies of a transform with a constant c, on two buffers x and y.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Butterfly {
    /// `y ^= x`, then `x ^= c * y`.
    Inverse,
    /// `x ^= c * y`, then `y ^= x`.
    Forward,
    /// The result of `Inverse`, which is added to the target.
    InverseAdd,
}

/// Buffers of one length, a multiple of [`UNIT`] above 0. `B` is the type of the slices that the list borrows.
pub(crate) struct List<B> {
    list: Vec<SliceHeader>,
    bytes: usize,
    borrow: PhantomData<B>,
}

/// Buffers that a transform reads and writes.
pub(crate) type Buffers<'a> = List<&'a mut [u8]>;

/// Buffers that a transform only reads.
pub(crate) type Inputs<'a> = List<&'a [u8]>;

impl<B> List<B> {
    fn of(list: Vec<SliceHeader>, bytes: usize) -> Self {
        assert!(bytes != 0 && bytes.is_multiple_of(UNIT));
        assert!(list.iter().all(|buffer| buffer.len == bytes));
        let borrow = PhantomData;
        Self {
            list,
            bytes,
            borrow,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.list.len()
    }

    /// The borrow of `self` keeps every method that writes away.
    pub(crate) fn as_source(&self) -> Source<'_> {
        let (list, bytes) = (&self.list[..], self.bytes);
        Source { list, bytes }
    }
}

impl<'a> Inputs<'a> {
    /// `list` lends its memory, which [`Inputs::into_list`] hands back.
    pub(crate) fn new(
        mut list: Vec<SliceHeader>,
        buffers: impl IntoIterator<Item = &'a [u8]>,
        bytes: usize,
    ) -> Self {
        list.clear();
        list.extend(buffers.into_iter().map(SliceHeader::input));
        Self::of(list, bytes)
    }

    pub(crate) fn into_list(self) -> Vec<SliceHeader> {
        self.list
    }
}

impl<'a> Buffers<'a> {
    pub(crate) fn new(buffers: impl IntoIterator<Item = &'a mut [u8]>, bytes: usize) -> Self {
        Self::of(
            buffers.into_iter().map(SliceHeader::output).collect(),
            bytes,
        )
    }

    pub(crate) fn get_mut(&mut self, index: usize) -> &mut [u8] {
        // SAFETY: the entry came from a `&mut` slice of `bytes` bytes that `self` borrows for `'a`, and `self` is borrowed
        // for writing.
        unsafe { std::slice::from_raw_parts_mut(self.list[index].base, self.bytes) }
    }

    /// Two different buffers.
    pub(crate) fn pair_mut(&mut self, x: usize, y: usize) -> [&mut [u8]; 2] {
        assert_ne!(x, y);
        // SAFETY: as in `get_mut`. The entries came from different `&mut` slices, so the two do not overlap.
        [x, y].map(|index| unsafe {
            std::slice::from_raw_parts_mut(self.list[index].base, self.bytes)
        })
    }
}

/// What a step of a transform reads: the list of [`Inputs`], or that of [`Buffers`] which another step wrote.
#[derive(Clone, Copy)]
pub(crate) struct Source<'a> {
    list: &'a [SliceHeader],
    bytes: usize,
}

impl<'a> Source<'a> {
    pub(crate) fn get(self, index: usize) -> &'a [u8] {
        // SAFETY: the entry came from a slice of `bytes` bytes, and nothing writes to it while the list is borrowed.
        unsafe { std::slice::from_raw_parts(self.list[index].base, self.bytes) }
    }
}

/// The part of a list that a step of a transform works on: the buffers from `first` on, in pairs that are `stride` apart.
/// One layer takes 2 strides of them, and two layers take 4.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Block {
    pub first: usize,
    pub stride: usize,
}

/// The kernels of one set for one field. Only [`LeoKernels::allowed`] makes a value, so the CPU can run what the value
/// holds.
#[derive(Clone, Copy)]
pub(crate) struct LeoKernels {
    set: &'static KernelSet,
    leopard: &'static LeopardKernels,
    field: &'static FieldKernels,
    element_bytes: usize,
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
            Some(Self {
                set,
                leopard,
                field,
                element_bytes,
            })
        })
    }

    pub(crate) fn name(self) -> &'static str {
        self.set.name
    }

    /// How each multiply of a constant is written. The 1x1 kernels of the matrix codec, which multiply in GF(2^8), read
    /// every table twice.
    pub(crate) fn form(self) -> Form {
        match self.set.form {
            Form::Matrix => Form::Matrix,
            Form::Nibbles(_) => Form::Nibbles(32 / self.element_bytes),
        }
    }

    /// The words per constant. A constant is one multiply for each pair of a byte of the element and a byte of the
    /// product.
    pub(crate) fn words(self) -> usize {
        self.element_bytes * self.element_bytes * self.form().words()
    }

    /// Adds `input` to `output`, up to the last whole pass, and returns the count of bytes it added.
    pub(crate) fn add(self, output: &mut [u8], input: &[u8]) -> usize {
        let (pass, kernel) = self.leopard.add;
        let bytes = output.len().min(input.len());
        let whole = bytes - bytes % pass;
        if whole != 0 {
            // SAFETY: both buffers hold at least `whole` bytes, a multiple of the pass, and they do not overlap. The
            // rest is as in `run`.
            unsafe { kernel(output.as_mut_ptr(), input.as_ptr(), whole) }
        }
        whole
    }

    /// Multiplies `input` by `constant`. With `clear` it overwrites `output`, and without it adds. Both have one length, a
    /// multiple of [`UNIT`].
    pub(crate) fn multiply(self, output: &mut [u8], input: &[u8], constant: &[u64], clear: bool) {
        let bytes = output.len();
        assert!(bytes == input.len() && bytes.is_multiple_of(UNIT));
        assert_eq!(constant.len(), self.words(), "the constant of another set");
        let Some([write, add]) = self.field.multiply else {
            let done = multiply_one(self.set, constant, input, output, clear);
            debug_assert_eq!(done, bytes);
            return;
        };
        let kernel = if clear { write } else { add };
        if bytes != 0 {
            // SAFETY: `output` is valid for reads and writes of `bytes` bytes and `input` for reads, and the two do not
            // overlap. The rest is as in `run`.
            unsafe {
                kernel(
                    constant.as_ptr(),
                    input.as_ptr(),
                    output.as_mut_ptr(),
                    bytes,
                )
            }
        }
    }

    /// Runs one layer of a transform with one constant, or two layers with three. The call reads `from`, or `to` itself
    /// without it. `None` is the constant 0. Three constants belong to the first pair of buffers, to both pairs at twice the
    /// distance, and to the second pair.
    ///
    /// Of three constants, either none is 0 or the first two are. The skew tables hold no other case. No kernel runs one
    /// layer of [`Butterfly::InverseAdd`].
    pub(crate) fn layers<const N: usize>(
        self,
        butterfly: Butterfly,
        to: &mut Buffers,
        from: Option<Source>,
        block: Block,
        constants: [Option<&[u64]>; N],
    ) {
        const { assert!(N == 1 || N == 3) };
        let index = butterfly as usize;
        let kernel = match (constants[0], self.field.zero) {
            _ if N == 1 => self.field.layers[3 + index],
            (None, Some(zero)) => zero[index],
            _ => self.field.layers[index],
        };
        let mut words = [0; 3 * MOST_WORDS];
        for (part, constant) in words.chunks_exact_mut(self.words()).zip(constants) {
            if let Some(constant) = constant {
                part.copy_from_slice(constant);
            }
        }
        // SAFETY: the kernel codes one layer or two, and `words` holds the words of its constants.
        unsafe { run(kernel, N + 1, to, from, block, &words) }
    }
}

/// Runs a kernel over a block of `width` strides.
///
/// # Safety
///
/// The CPU can run the kernel, which [`LeoKernels::allowed`] checked. The kernel reads `width` strides of buffers and no
/// word behind `constants`.
unsafe fn run(
    kernel: LayerFn,
    width: usize,
    to: &mut Buffers,
    from: Option<Source>,
    block: Block,
    constants: &[u64],
) {
    let Block { first, stride } = block;
    assert!(first + width * stride <= to.list.len());
    let source = match from {
        Some(from) => {
            assert!(from.bytes == to.bytes && first + width * stride <= from.list.len());
            &from.list[first..]
        }
        None => &to.list[first..],
    };
    let target = to.list[first..].as_ptr();
    // SAFETY: every buffer of the block is an entry of its list, as the asserts prove. An entry of `to` is valid for reads
    // and writes of `to.bytes` bytes, and an entry of `from` for reads. The buffers of `to` do not overlap, and those of
    // `from` are borrowed for reading, so they lie apart from `to`. The count of bytes is a multiple of `UNIT` above 0,
    // and the kernel touches no byte beyond it. `xtask lower` checked that the kernel keeps to the convention of its type
    // and calls nothing.
    unsafe {
        kernel(
            target,
            source.as_ptr(),
            stride,
            to.bytes,
            constants.as_ptr(),
        )
    }
}
