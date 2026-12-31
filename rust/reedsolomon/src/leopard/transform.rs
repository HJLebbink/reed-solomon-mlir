//! The transforms of a Leopard codec, over a list of buffers whose count is a power of two.
//!
//! A transform runs its layers in pairs. The layers of the strides `d` and `2d` split the buffers into
//! blocks of `4d` and read three skew entries per block. A size that is not a power of four leaves the
//! layer of the stride 1. The inverse transform starts with it, and the forward one ends with it.
//!
//! `window` is the index where the skew entries of a transform start. Every forward transform starts at 0.

use super::field::Element;
use super::kernel::Kernels;
use crate::machine_leo::{Block, Buffers, Butterfly, Source};

/// Runs the inverse transform. It reads `from`, or `buffers` itself without it, and writes `buffers`.
///
/// The buffers from `limit` on hold zeros. The blocks of a step that start there stay as they are in `buffers`, so the
/// caller clears them.
///
/// With `sum`, the call adds the result to it, and `buffers` holds no result.
pub(crate) fn inverse<E: Element>(
    kernels: &Kernels<E>,
    buffers: &mut Buffers,
    mut from: Option<Source>,
    limit: usize,
    window: usize,
    mut sum: Option<&mut Buffers>,
) {
    let size = buffers.len();
    let mut stride = 1;
    if let (1, Some(from), None) = (size, from, &sum) {
        buffers.get_mut(0).copy_from_slice(from.get(0));
    }
    if !size.trailing_zeros().is_multiple_of(2) {
        for first in (0..limit).step_by(2) {
            let exponent = E::tables().skew[window + first];
            let block = Block { first, stride };
            kernels.layer(Butterfly::Inverse, buffers, from, block, exponent);
        }
        (from, stride) = (None, 2);
    }
    while stride < size {
        // A kernel can add in the last step.
        let mut target = sum.take_if(|_| 4 * stride == size && kernels.can_add());
        for first in (0..limit).step_by(4 * stride) {
            let exponents = group_exponents(window + first, stride);
            let block = Block { first, stride };
            if let Some(sum) = &mut target {
                let from = from.unwrap_or_else(|| buffers.as_source());
                kernels.layers(Butterfly::InverseAdd, sum, Some(from), block, exponents);
            } else {
                kernels.layers(Butterfly::Inverse, buffers, from, block, exponents);
            }
        }
        from = None;
        stride *= 4;
    }
    if let Some(sum) = sum {
        let from = from.unwrap_or_else(|| buffers.as_source());
        for index in 0..size {
            kernels.add(sum.get_mut(index), from.get(index));
        }
    }
}

/// Runs the forward transform. Only the buffers at the indices `wanted` hold their result afterwards. `wanted` ascends. A
/// block without a wanted buffer changes no other block, so it is left out.
pub(crate) fn forward<E: Element>(kernels: &Kernels<E>, buffers: &mut Buffers, wanted: &[usize]) {
    let mut span = buffers.len();
    while span > 1 {
        for first in blocks(wanted, span) {
            // A size that is no power of four leaves one layer for the end.
            if span == 2 {
                let block = Block { first, stride: 1 };
                let exponent = E::tables().skew[first];
                kernels.layer(Butterfly::Forward, buffers, None, block, exponent);
            } else {
                let stride = span / 4;
                let exponents = group_exponents(first, stride);
                let block = Block { first, stride };
                kernels.layers(Butterfly::Forward, buffers, None, block, exponents);
            }
        }
        span /= 4;
    }
}

/// The starts of the blocks of `span` buffers that hold a wanted buffer. `span` is a power of two, and `wanted` ascends.
fn blocks(wanted: &[usize], span: usize) -> impl Iterator<Item = usize> {
    let mut last = None;
    wanted
        .iter()
        .map(move |at| at & !(span - 1))
        .filter(move |&first| last.replace(first) != Some(first))
}

/// Replaces the polynomial whose coefficients the buffers hold by its formal derivative, which is what
/// a rebuild runs between its two transforms.
pub(crate) fn derivative<E: Element>(kernels: &Kernels<E>, buffers: &mut Buffers) {
    for i in 1..buffers.len() {
        let lowest_bit = 1 << i.trailing_zeros();
        for j in 0..lowest_bit {
            let [output, input] = buffers.pair_mut(i - lowest_bit + j, i + j);
            kernels.add(output, input);
        }
    }
}

/// The three skew entries of the block of four strides that starts at the index `start` of the table.
fn group_exponents<E: Element>(start: usize, stride: usize) -> [E; 3] {
    let skew = &E::tables().skew;
    [1, 2, 3].map(|distance| skew[start + distance * stride - 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernels of two layers cover only two mixes of the element 0 in the three skew entries of a
    /// group. This walks every block that starts at a multiple of its own span, which are the blocks of
    /// every transform of the field, and finds no third mix.
    fn assert_groups_have_two_mixes<E: Element>() {
        let mut stride = 1;
        let mut found = [false; 2];
        while 4 * stride <= E::COUNT {
            for start in (0..E::COUNT).step_by(4 * stride) {
                match group_exponents::<E>(start, stride).map(|entry| entry == E::ORDER) {
                    [false, false, false] => found[0] = true,
                    [true, true, false] => found[1] = true,
                    mix => panic!("stride {stride}, block {start}: the zero entries are {mix:?}"),
                }
            }
            stride *= 4;
        }
        assert_eq!(found, [true; 2]);
    }

    #[test]
    fn every_group_has_a_kernel_of_two_layers() {
        assert_groups_have_two_mixes::<u8>();
        assert_groups_have_two_mixes::<u16>();
    }
}
