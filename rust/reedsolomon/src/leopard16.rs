//! The Leopard codec of GF(2^16), which codes a block with a fast Fourier transform.
//!
//! [`crate::leopard`] holds the codec. This module adds the field and the two multiplies that a caller
//! can run on their own.
//!
//! A shard holds its elements in units of 64 bytes. The first 32 bytes of a unit are the low bytes of 32
//! elements, and the next 32 bytes are the high bytes of the same elements.

mod kernel;
#[cfg(test)]
mod tests;

use crate::leopard::field::Element;
use crate::leopard::kernel::Kernels;
use crate::leopard::{Leopard, UNIT};
use crate::options::IsaSet;
use crate::{Error, Options, Shard};

/// The most bytes of a shard that one pass works on.
const MAX_CHUNK: usize = 64 << 10;

/// The Leopard codec of GF(2^16) of one shape. One value serves any number of threads.
#[derive(Debug)]
pub(crate) struct Leopard16 {
    pub(crate) codec: Leopard<u16>,
}

impl Leopard16 {
    /// Builds the codec of a shape with at least one data shard and one parity shard.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidShardCount`] when one of the two counts is 0.
    /// - [`Error::TooManyShards`] when the shape has more than 65536 shards.
    /// - [`Error::UnsupportedShape`] when the data shards and the parity shards together are more than
    ///   65536, with the parity shards rounded up to a power of two.
    pub(crate) fn new(
        data_shards: usize,
        parity_shards: usize,
        options: &Options,
    ) -> Result<Self, Error> {
        let kernels = Kernels::allowed(options.isa_off);
        let codec = Leopard::new(data_shards, parity_shards, MAX_CHUNK, kernels)?;
        Ok(Self { codec })
    }

    /// Fills `parity` from `data`. The lists hold the shards of the shape, and every shard has the
    /// same length, which is a multiple of 64 and not 0.
    pub(crate) fn encode(&self, data: &[&[u8]], parity: &mut [&mut [u8]]) {
        self.codec.encode(data, parity);
    }

    /// Rebuilds the wanted shards of `shards`, which holds at least as many present shards as the shape has data
    /// shards. Every buffer holds `size` bytes, which is a multiple of 64.
    pub(crate) fn rebuild(&self, shards: &mut [Shard], size: usize) {
        let lost: Vec<bool> = shards.iter().map(|shard| !shard.is_present()).collect();
        self.codec.rebuild(shards, &self.codec.locator(&lost), size);
    }
}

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
