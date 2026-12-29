//! The transforms of a Leopard codec, over a list of buffers whose count is a power of two.
//!
//! A transform runs its layers in pairs. The layers of the strides `d` and `2d` split the buffers into
//! blocks of `4d` and read three skew entries per block. A size that is not a power of four leaves one
//! layer of its own: the widest one of the inverse transform, and the stride 1 of the forward one.
//!
//! `window` is the index where the skew entries of a transform start.

use super::field::Element;
use super::kernel::Kernels;

/// Runs the inverse transform. The caller vouches that every buffer from `limit` on holds zeros. The
/// blocks that start there stay zero, so the transform skips them.
pub(crate) fn inverse<E: Element>(
    kernels: &Kernels<E>,
    buffers: &mut [&mut [u8]],
    limit: usize,
    window: usize,
) {
    let size = buffers.len();
    let mut stride = 1;
    while 4 * stride <= size {
        for_each_group(buffers, stride, limit, window, |group, exponents| {
            kernels.inverse_group(group, exponents);
        });
        stride *= 4;
    }
    if stride < size {
        let exponent = E::tables().skew[window + stride - 1];
        let (lower, upper) = buffers.split_at_mut(stride);
        for (x, y) in lower.iter_mut().zip(upper) {
            kernels.inverse_butterfly(x, y, exponent);
        }
    }
}

/// Runs the forward transform. Only the buffers below `limit` hold their result afterwards, because the
/// transform skips the blocks that start behind them.
pub(crate) fn forward<E: Element>(
    kernels: &Kernels<E>,
    buffers: &mut [&mut [u8]],
    limit: usize,
    window: usize,
) {
    let size = buffers.len();
    let mut stride = size / 4;
    while stride >= 1 {
        for_each_group(buffers, stride, limit, window, |group, exponents| {
            kernels.forward_group(group, exponents);
        });
        stride /= 4;
    }
    let is_power_of_four = size.trailing_zeros() % 2 == 0;
    if !is_power_of_four {
        let skew = &E::tables().skew;
        let pairs = buffers.chunks_exact_mut(2).take(limit.div_ceil(2));
        for (index, pair) in pairs.enumerate() {
            if let [x, y] = pair {
                kernels.forward_butterfly(x, y, skew[window + 2 * index]);
            }
        }
    }
}

/// Replaces the polynomial whose coefficients the buffers hold by its formal derivative, which is what
/// a rebuild runs between its two transforms.
pub(crate) fn derivative<E: Element>(kernels: &Kernels<E>, buffers: &mut [&mut [u8]]) {
    for i in 1..buffers.len() {
        let lowest_bit = 1 << i.trailing_zeros();
        let (lower, upper) = buffers.split_at_mut(i);
        for (output, input) in lower[i - lowest_bit..].iter_mut().zip(upper) {
            kernels.add(output, input);
        }
    }
}

/// Calls `run` for every group of four buffers that the layers of `stride` and of twice that stride
/// combine, in the blocks that start below `limit`. The exponents are the skew entries of the group at
/// the distances one, two and three strides.
fn for_each_group<E: Element>(
    buffers: &mut [&mut [u8]],
    stride: usize,
    limit: usize,
    window: usize,
    run: impl Fn([&mut [u8]; 4], [E; 3]),
) {
    let span = 4 * stride;
    let blocks = buffers.chunks_exact_mut(span).take(limit.div_ceil(span));
    for (index, block) in blocks.enumerate() {
        let exponents = group_exponents(window + index * span, stride);
        let (first, rest) = block.split_at_mut(stride);
        let (second, rest) = rest.split_at_mut(stride);
        let (third, fourth) = rest.split_at_mut(stride);
        for (((a, b), c), d) in first.iter_mut().zip(second).zip(third).zip(fourth) {
            run([a, b, c, d], exponents);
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

    /// The kernels of four buffers cover only two mixes of the element 0 in the three skew entries of a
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
    fn every_group_has_a_kernel_of_four_buffers() {
        assert_groups_have_two_mixes::<u8>();
        assert_groups_have_two_mixes::<u16>();
    }
}
