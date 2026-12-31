//! The Leopard codecs, one for each field of [`field::Element`].
//!
//! A Leopard codec codes a block with a fast Fourier transform instead of a coding matrix. The codec
//! of a shape with `k` data shards and `p` parity shards works with two transform sizes:
//!
//! - `m`, the least power of two that is at least `p`. An encode cuts the data shards into groups of
//!   `m` shards.
//! - `n`, the least power of two that is at least `m + k`. A rebuild transforms the whole block at once.
//!
//! An encode runs the inverse transform over every group, adds the groups together, and runs the
//! forward transform over the sum. The first `p` buffers then hold the parity shards.
//!
//! A rebuild gives every shard a position: the parity shards start at position 0, and the data shards
//! start at position `m`. It multiplies each present shard by the factor of its position, runs the
//! inverse transform, the formal derivative and the forward transform, and divides each lost shard by
//! the factor of its position. The factors come from the error locator of the lost positions.
//!
//! The bytes of one unit of [`UNIT`] bytes depend only on the same unit of the other shards. A call
//! therefore walks the shards in chunks of whole units, so that its buffers stay in the cache.

pub(crate) mod field;
mod gf16;
mod gf8;
pub(crate) mod kernel;
#[cfg(test)]
pub(crate) mod tests;
mod transform;

use crate::cache::{Cache, Pattern, pattern};
use crate::pool::Pool;
use crate::{Error, MAX_SHARDS, Options, Shard};
use field::Element;
use kernel::Kernels;
use std::sync::Arc;

/// The smallest piece of a shard that a codec codes on its own.
pub(crate) const UNIT: usize = 64;

/// The count of elements of the larger field.
const MAX_TOTAL: usize = 1 << 16;

/// The least chunk, in bytes.
const MIN_CHUNK: usize = 1 << 12;

/// The size that all buffers of a pass together should not exceed.
const WORKING_SET: usize = 32 << 20;

/// Codes blocks of one shape in the field of `E`.
#[derive(Debug)]
pub(crate) struct Leopard<E: Element> {
    data_shards: usize,
    parity_shards: usize,
    /// `m` in the text above.
    group_size: usize,
    /// `n` in the text above.
    rebuild_size: usize,
    kernels: Kernels<E>,
    /// What [`field::error_locator`] needs for this size.
    folded_walsh: Vec<E>,
    /// Error locators of earlier rebuilds by their lost shards. `None` when the caller turned the cache off, or when a
    /// [`Pattern`] cannot hold the shape.
    locators: Option<Cache<Pattern, Vec<E>>>,
}

impl<E: Element> Leopard<E> {
    /// Builds the codec of a shape.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidShardCount`] when one of the two counts is 0.
    /// - [`Error::TooManyShards`] when the counts add up to more than 65536.
    /// - [`Error::UnsupportedShape`] when the groups of data shards reach past the skew table. That is
    ///   the case when the data shards and `m` together are more than the elements of the field.
    pub(crate) fn new(
        data_shards: usize,
        parity_shards: usize,
        options: &Options,
    ) -> Result<Self, Error> {
        if data_shards == 0 || parity_shards == 0 {
            return Err(Error::InvalidShardCount);
        }
        let total = data_shards
            .checked_add(parity_shards)
            .filter(|&total| total <= MAX_TOTAL)
            .ok_or(Error::TooManyShards)?;
        let group_size = parity_shards.next_power_of_two();
        if group_size + data_shards > E::COUNT {
            return Err(Error::UnsupportedShape);
        }
        let rebuild_size = (group_size + data_shards).next_power_of_two();
        Ok(Self {
            data_shards,
            parity_shards,
            group_size,
            rebuild_size,
            kernels: Kernels::allowed(options.isa_off),
            folded_walsh: field::fold_walsh(rebuild_size),
            locators: (options.inversion_cache && total <= MAX_SHARDS).then(Cache::default),
        })
    }

    /// All shards have one length, a multiple of [`UNIT`] above 0. `pool` provides the scratch memory.
    pub(crate) fn encode(&self, data: &[&[u8]], parity: &mut [&mut [u8]], pool: &Pool) {
        debug_assert_eq!(data.len(), self.data_shards);
        debug_assert_eq!(parity.len(), self.parity_shards);
        let size = data[0].len();
        let m = self.group_size;
        // The transform runs in the parity shards themselves, which saves a copy. `pool` provides the other buffers.
        let padding = m - self.parity_shards;
        let group_buffers = if self.data_shards > m { m } else { 0 };
        let chunk = self.chunk(size, 2 * m);
        let mut scratch = pool.take(padding + group_buffers, chunk);
        for start in (0..size).step_by(chunk) {
            let range = start..size.min(start + chunk);
            let mut spare = scratch.heads_mut(range.len());
            let mut sum: Vec<&mut [u8]> = parity
                .iter_mut()
                .map(|shard| &mut shard[range.clone()])
                .chain(spare.by_ref().take(padding))
                .collect();
            let mut group: Vec<&mut [u8]> = spare.collect();
            for (index, shards) in data.chunks(m).enumerate() {
                let buffers = if index == 0 { &mut sum } else { &mut group };
                for (position, buffer) in buffers.iter_mut().enumerate() {
                    match shards.get(position) {
                        Some(shard) => buffer.copy_from_slice(&shard[range.clone()]),
                        None => buffer.fill(0),
                    }
                }
                // The window gives each group its own part of the skew table.
                transform::inverse(&self.kernels, buffers, shards.len(), (index + 1) * m);
                if index > 0 {
                    for (total, buffer) in sum.iter_mut().zip(&group) {
                        self.kernels.add(total, buffer);
                    }
                }
            }
            transform::forward(&self.kernels, &mut sum, self.parity_shards);
        }
        pool.put(scratch);
    }

    /// The factors of all positions, as exponents. They depend on every lost shard, also on those that the caller does
    /// not want.
    fn locator(&self, is_lost: impl Fn(usize) -> bool) -> Arc<Vec<E>> {
        let build = || {
            // The positions behind the parity shards count as lost. Those behind the data shards hold zeros, which the
            // codec knows, so they do not.
            let last = self.group_size + self.data_shards;
            let missing = (0..self.rebuild_size)
                .map(|position| position < last && self.shard_at(position).is_none_or(&is_lost));
            field::error_locator(missing, &self.folded_walsh)
        };
        let cached = self.locators.as_ref().and_then(|cache| {
            let total = self.data_shards + self.parity_shards;
            let lost = pattern((0..total).filter(|&shard| is_lost(shard)));
            cache.get(lost, |locator| locator.len() * E::BYTES, || Some(build()))
        });
        cached.unwrap_or_else(|| Arc::new(build()))
    }

    /// Rebuilds the wanted shards. The list has at least as many present shards as there are data shards. All buffers
    /// have `size` bytes, a multiple of [`UNIT`]. `pool` provides the scratch memory.
    pub(crate) fn rebuild(&self, shards: &mut [Shard], size: usize, pool: &Pool) {
        debug_assert_eq!(shards.len(), self.data_shards + self.parity_shards);
        let locator = self.locator(|shard| !shards[shard].is_present());
        // Both lists are ordered by position.
        let mut inputs: Vec<Option<&[u8]>> = vec![None; self.rebuild_size];
        let mut outputs: Vec<(usize, &mut [u8])> = Vec::new();
        for (index, shard) in shards.iter_mut().enumerate() {
            let position = self.position_of(index);
            match shard {
                Shard::Present(bytes) => inputs[position] = Some(bytes),
                Shard::Wanted(bytes) => outputs.push((position, bytes)),
                Shard::Lost => {}
            }
        }
        // The buffers from here on hold zeros, and the inverse transform keeps them.
        let input_limit = inputs
            .iter()
            .rposition(Option::is_some)
            .map_or(0, |last| last + 1);
        let output_limit = outputs
            .iter()
            .map(|&(position, _)| position + 1)
            .max()
            .unwrap_or(0);

        let chunk = self.chunk(size, self.rebuild_size);
        let mut scratch = pool.take(self.rebuild_size, chunk);
        for start in (0..size).step_by(chunk) {
            let range = start..size.min(start + chunk);
            let mut buffers: Vec<&mut [u8]> = scratch.heads_mut(range.len()).collect();
            for ((buffer, input), &factor) in buffers.iter_mut().zip(&inputs).zip(&*locator) {
                match input {
                    Some(shard) => self.kernels.multiply(buffer, &shard[range.clone()], factor),
                    None => buffer.fill(0),
                }
            }
            transform::inverse(&self.kernels, &mut buffers, input_limit, 0);
            transform::derivative(&self.kernels, &mut buffers);
            transform::forward(&self.kernels, &mut buffers, output_limit);
            for (position, output) in &mut outputs {
                let inverse_factor = field::inverse_exponent(locator[*position]);
                let output = &mut output[range.clone()];
                self.kernels
                    .multiply(output, buffers[*position], inverse_factor);
            }
        }
        pool.put(scratch);
    }

    /// The shard at a position, or `None` for a position that only fills up the transform.
    fn shard_at(&self, position: usize) -> Option<usize> {
        match position.checked_sub(self.group_size) {
            Some(shard) => (shard < self.data_shards).then_some(shard),
            None => (position < self.parity_shards).then_some(self.data_shards + position),
        }
    }

    fn position_of(&self, shard: usize) -> usize {
        match shard.checked_sub(self.data_shards) {
            Some(parity_shard) => parity_shard,
            None => self.group_size + shard,
        }
    }

    /// The bytes per shard of one pass over `buffers` buffers. The chunk shrinks until the buffers fit [`WORKING_SET`],
    /// down to [`MIN_CHUNK`].
    fn chunk(&self, size: usize, buffers: usize) -> usize {
        let mut chunk = size.min(E::MAX_CHUNK);
        while chunk > MIN_CHUNK && chunk > WORKING_SET / buffers {
            chunk = chunk / 2 / UNIT * UNIT;
        }
        chunk
    }
}
