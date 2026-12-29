//! The cache of the inverted matrices a rebuild needs.
//!
//! Two blocks of one shape that lost the same shards need the same inverse, and a storage server
//! rebuilds that pattern for every block of an object. A cache belongs to one codec, because its entries
//! are inverses of the matrix of that codec.

use crate::matrix::Matrix;
use crate::{Error, MAX_SHARDS};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};

/// The largest number of patterns one cache holds.
const MAX_PATTERNS: usize = 1024;

/// The largest number of coefficient bytes one cache holds. The bound leaves room for 16 inverses of the
/// widest shape and for many thousands of the shapes a storage server uses.
const MAX_BYTES: usize = 1 << 20;

/// The shards a rebuild reads, one bit per shard of the shape.
type Pattern = [u64; MAX_SHARDS / 64];

/// The inverted matrices of one codec by pattern. An entry that would pass a bound drops the entries
/// stored longest ago.
#[derive(Debug, Default)]
pub(crate) struct InverseCache {
    state: Mutex<State>,
}

#[derive(Debug, Default)]
struct State {
    inverses: HashMap<Pattern, Arc<Matrix>>,
    /// The key of every entry, oldest first.
    order: VecDeque<Pattern>,
    bytes: usize,
}

impl InverseCache {
    /// The inverse for the shards of `valid`, from the cache or from `invert`. The lock is free while
    /// `invert` runs, so two threads can compute one inverse at the same time. Both results are equal.
    pub(crate) fn get(
        &self,
        valid: &[usize],
        invert: impl FnOnce() -> Result<Matrix, Error>,
    ) -> Result<Arc<Matrix>, Error> {
        let mut key: Pattern = [0; MAX_SHARDS / 64];
        for &index in valid {
            key[index / 64] |= 1 << (index % 64);
        }
        if let Some(inverse) = self.lock().inverses.get(&key) {
            return Ok(Arc::clone(inverse));
        }
        let inverse = Arc::new(invert()?);
        let mut state = self.lock();
        if state.inverses.insert(key, Arc::clone(&inverse)).is_none() {
            state.order.push_back(key);
            state.bytes += matrix_bytes(&inverse);
            while state.order.len() > 1
                && (state.order.len() > MAX_PATTERNS || state.bytes > MAX_BYTES)
            {
                let oldest = state.order.pop_front();
                let dropped = oldest.and_then(|key| state.inverses.remove(&key));
                state.bytes -= dropped.map_or(0, |inverse| matrix_bytes(&inverse));
            }
        }
        Ok(inverse)
    }

    /// The state. No caller code runs under the lock, so a poisoned lock still guards a whole state.
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The coefficient bytes of a square matrix.
fn matrix_bytes(inverse: &Matrix) -> usize {
    inverse.len() * inverse.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cache computes an inverse once per pattern and stays inside both of its bounds.
    #[test]
    fn a_cache_reuses_an_inverse_and_keeps_its_bounds() {
        let cache = InverseCache::default();
        let width = 64;
        for round in 0..2 {
            for first in 0..100 {
                let valid: Vec<usize> = (first..first + width).collect();
                let mut computed = false;
                let inverse = cache.get(&valid, || {
                    computed = true;
                    Ok(vec![vec![first as u8; width]; width])
                });
                assert_eq!(inverse.unwrap()[0][0], first as u8);
                assert_eq!(computed, round == 0, "round {round}, pattern {first}");
            }
        }
        for first in 0..190 {
            for last in 200..256 {
                cache
                    .get(&[first, last], || Ok(vec![vec![0; width]; width]))
                    .unwrap();
            }
        }
        let state = cache.lock();
        assert!(state.order.len() <= MAX_PATTERNS && state.bytes <= MAX_BYTES);
        assert_eq!(state.order.len(), state.inverses.len());
        assert_eq!(state.bytes, state.order.len() * width * width);
    }

    /// A pattern that cannot be inverted leaves no entry behind.
    #[test]
    fn a_failed_inversion_is_not_kept() {
        let cache = InverseCache::default();
        let failed = cache.get(&[1, 2], || Err(Error::SingularMatrix));
        assert_eq!(failed.err(), Some(Error::SingularMatrix));
        assert!(cache.get(&[1, 2], || Ok(vec![vec![1]])).is_ok());
    }
}
