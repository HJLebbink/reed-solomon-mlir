//! The arithmetic of GF(2^16), the field of the Leopard codec for more than 256 shards.
//!
//! A buffer holds its elements in units of 64 bytes, as a shard of that codec does. The first 32 bytes of
//! a unit are the low bytes of 32 elements, and the next 32 bytes are their high bytes.

use crate::leopard::UNIT;
use crate::leopard::field::Element;
use crate::leopard::kernel::Kernels;
use crate::options::IsaSet;

/// The product of two elements of the field.
pub fn multiply(a: u16, b: u16) -> u16 {
    let tables = u16::tables();
    if b == 0 {
        return 0;
    }
    tables.product(a, tables.log[usize::from(b)])
}

/// Adds the product of every element of `input` with `scalar` into `output`, with the fastest kernel of
/// the running CPU.
///
/// # Panics
///
/// When the slices differ in length, or when their length is not a multiple of 64.
pub fn multiply_slice_add(scalar: u16, input: &[u8], output: &mut [u8]) {
    assert_eq!(input.len(), output.len(), "the slices differ in length");
    assert_eq!(
        input.len() % UNIT,
        0,
        "the slices do not hold a whole count of 64 bytes"
    );
    if scalar == 0 {
        return;
    }
    let exponent = u16::tables().log[usize::from(scalar)];
    Kernels::allowed(IsaSet::default()).multiply_add(output, input, exponent);
}
