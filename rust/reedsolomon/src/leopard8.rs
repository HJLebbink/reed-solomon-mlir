//! The Leopard codec of GF(2^8), which codes a block with a fast Fourier transform.
//!
//! [`crate::leopard`] holds the codec. This module adds the field and the cache of the error locators.

mod kernel;
#[cfg(test)]
mod tests;

use crate::leopard::kernel::Kernels;
use crate::leopard::Leopard;
use crate::{Error, Options, Shard};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// The most bytes of a shard that one pass works on.
const MAX_CHUNK: usize = 32 << 10;

/// The largest shape that keeps its error locators. The key of the cache has one bit per shard.
const MAX_CACHED_SHARDS: usize = u64::BITS as usize;

/// The most error locators that one codec keeps.
const MAX_CACHED_PATTERNS: usize = 1024;

/// The Leopard codec of GF(2^8) of one shape. One value serves any number of threads.
#[derive(Debug)]
pub(crate) struct Leopard8 {
    pub(crate) codec: Leopard<u8>,
    /// The error locators of earlier rebuilds, or `None` where the shape is too large or the caller
    /// turned the cache off.
    locators: Option<LocatorCache>,
}

impl Leopard8 {
    /// Builds the codec of a shape with at least one data shard and one parity shard.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidShardCount`] when one of the two counts is 0.
    /// - [`Error::TooManyShards`] when the shape has more than 65536 shards.
    /// - [`Error::UnsupportedShape`] when the data shards and the parity shards together are more than
    ///   256, with the parity shards rounded up to a power of two.
    pub(crate) fn new(
        data_shards: usize,
        parity_shards: usize,
        options: &Options,
    ) -> Result<Self, Error> {
        let kernels = Kernels::allowed(options.isa_off);
        let codec = Leopard::new(data_shards, parity_shards, MAX_CHUNK, kernels)?;
        let is_cached = options.inversion_cache && codec.total_shards() <= MAX_CACHED_SHARDS;
        Ok(Self {
            codec,
            locators: is_cached.then(LocatorCache::default),
        })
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
        self.codec.rebuild(shards, &self.locator(&lost), size);
    }

    /// The error locator of a loss pattern, from the cache where the codec has one.
    fn locator(&self, lost: &[bool]) -> Arc<[u8]> {
        let build = || self.codec.locator(lost).into();
        match &self.locators {
            Some(cache) => cache.get(pattern_key(lost), build),
            None => build(),
        }
    }
}

/// The cache key of a loss pattern of at most 64 shards: bit `i` says whether shard `i` is lost.
///
/// The key holds the lost parity shards of a rebuild that fills only data shards too, because the
/// factors depend on them.
fn pattern_key(lost: &[bool]) -> u64 {
    lost.iter()
        .rev()
        .fold(0, |key, &lost| key << 1 | u64::from(lost))
}

/// The error locators that one codec has worked out, by their loss pattern.
#[derive(Debug, Default)]
struct LocatorCache {
    by_pattern: Mutex<HashMap<u64, Arc<[u8]>>>,
}

impl LocatorCache {
    /// The locator of a pattern. `build` works it out where the cache does not hold it.
    ///
    /// The lock is free while `build` runs, so two threads may work out the same locator. A full cache
    /// starts over empty, because a locator is cheap to work out again.
    fn get(&self, key: u64, build: impl FnOnce() -> Arc<[u8]>) -> Arc<[u8]> {
        if let Some(locator) = self.by_pattern().get(&key) {
            return Arc::clone(locator);
        }
        let locator = build();
        let mut by_pattern = self.by_pattern();
        if by_pattern.len() >= MAX_CACHED_PATTERNS {
            by_pattern.clear();
        }
        by_pattern.insert(key, Arc::clone(&locator));
        locator
    }

    /// The map under its lock. Every entry of the map is whole at any time, so the lock stays usable
    /// after a thread that held it panicked.
    fn by_pattern(&self) -> MutexGuard<'_, HashMap<u64, Arc<[u8]>>> {
        self.by_pattern
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}
