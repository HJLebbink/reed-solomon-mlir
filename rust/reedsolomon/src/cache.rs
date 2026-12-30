//! The cache of what a codec works out for a pattern, so that the next call of that pattern skips the work.
//!
//! Two blocks of one shape that lost the same shards need the same inverse, the same error locator and the same
//! kernels. A storage server rebuilds that pattern for every block of an object.

use crate::MAX_SHARDS;
use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// The largest number of values one cache holds.
const MAX_VALUES: usize = 1024;

/// The largest number of bytes one cache holds. The bound leaves room for [`MAX_VALUES`] values of every shape a
/// storage server uses. The largest is the plan of 8 lost shards of 8+8 on a CPU without GFNI, with 64 bytes for
/// each of its 64 coefficients.
const MAX_BYTES: usize = 8 << 20;

/// A set of shards of one shape, one bit per shard.
pub(crate) type Pattern = [u64; MAX_SHARDS / 64];

/// The set of the shards that `shards` names, all of them below [`MAX_SHARDS`].
pub(crate) fn pattern(shards: impl IntoIterator<Item = usize>) -> Pattern {
    let mut pattern = Pattern::default();
    for index in shards {
        pattern[index / 64] |= 1 << (index % 64);
    }
    pattern
}

/// The values worked out so far, by key. A value that would pass a bound drops the values stored longest ago.
#[derive(Debug)]
pub(crate) struct Cache<K, V> {
    state: Mutex<State<K, V>>,
}

#[derive(Debug)]
struct State<K, V> {
    values: HashMap<K, Arc<V>>,
    /// The key and the bytes of every value, oldest first.
    order: VecDeque<(K, usize)>,
    bytes: usize,
}

impl<K, V> Default for Cache<K, V> {
    fn default() -> Self {
        Self {
            state: Mutex::new(State {
                values: HashMap::new(),
                order: VecDeque::new(),
                bytes: 0,
            }),
        }
    }
}

impl<K: Clone + Eq + Hash, V> Cache<K, V> {
    /// The value of `key`, from the cache or from `build`. A new value counts as the bytes that `size` answers.
    /// A `build` that answers `None` leaves nothing in the cache.
    ///
    /// The lock is free while `build` runs, so two threads can work out one value at the same time. Both values
    /// are equal.
    pub(crate) fn get(
        &self,
        key: K,
        size: impl FnOnce(&V) -> usize,
        build: impl FnOnce() -> Option<V>,
    ) -> Option<Arc<V>> {
        if let Some(value) = self.lock().values.get(&key) {
            return Some(Arc::clone(value));
        }
        let value = Arc::new(build()?);
        let bytes = size(&value);
        let mut state = self.lock();
        if state
            .values
            .insert(key.clone(), Arc::clone(&value))
            .is_none()
        {
            state.order.push_back((key, bytes));
            state.bytes += bytes;
            // The value stored last always stays.
            while state.order.len() > 1
                && (state.order.len() > MAX_VALUES || state.bytes > MAX_BYTES)
            {
                if let Some((oldest, bytes)) = state.order.pop_front() {
                    state.values.remove(&oldest);
                    state.bytes -= bytes;
                }
            }
        }
        Some(value)
    }

    /// The state. No caller code runs under the lock, so a poisoned lock still guards a whole state.
    fn lock(&self) -> MutexGuard<'_, State<K, V>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cache works a value out once per key and stays inside both of its bounds. It drops the oldest value
    /// first and never the newest one, however large that one is.
    #[test]
    fn a_cache_reuses_a_value_and_keeps_its_bounds() {
        for (bytes, held) in [
            (1, MAX_VALUES),
            (MAX_BYTES / 16, 16),
            (MAX_BYTES, 1),
            (2 * MAX_BYTES, 1),
        ] {
            let cache = Cache::default();
            for key in 0..3 * held {
                assert_eq!(
                    cache.get(key, |_| bytes, || Some(key)).as_deref(),
                    Some(&key)
                );
                let again = cache.get(key, |_| bytes, || panic!("the cache lost {key}"));
                assert_eq!(again.as_deref(), Some(&key));
            }
            let state = cache.lock();
            assert_eq!(state.values.len(), held);
            assert_eq!(state.order.len(), held);
            assert_eq!(state.bytes, held * bytes);
            assert!((2 * held..3 * held).all(|key| state.values.contains_key(&key)));
        }
    }

    /// A key without a value leaves no entry behind.
    #[test]
    fn a_failed_build_is_not_kept() {
        let cache = Cache::default();
        assert_eq!(cache.get(1, |_| 1, || None), None);
        assert_eq!(cache.get(1, |_| 1, || Some(2)).as_deref(), Some(&2));
    }

    /// Every shard has a bit of its own.
    #[test]
    fn a_pattern_tells_shards_apart() {
        assert_eq!(pattern([0, 63, 64, 255]), [1 << 63 | 1, 1, 0, 1 << 63]);
    }
}
