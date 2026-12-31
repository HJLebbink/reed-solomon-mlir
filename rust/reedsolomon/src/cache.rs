//! The blocks of an object usually lose the same shards, because the same drives are missing. A codec therefore keeps
//! what it computed for a loss: the inverted matrix, the error locator, or the plan of the kernels.

use crate::MAX_SHARDS;
use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

const MAX_VALUES: usize = 1024;

/// Room for [`MAX_VALUES`] values of every shape that MinIO uses. The largest is the plan for 8 lost shards of 8+8
/// without GFNI: 64 coefficients of 64 bytes.
const MAX_BYTES: usize = 8 << 20;

/// A set of shards, one bit each.
pub(crate) type Pattern = [u64; MAX_SHARDS / 64];

/// The set of `shards`, all below [`MAX_SHARDS`].
pub(crate) fn pattern(shards: impl IntoIterator<Item = usize>) -> Pattern {
    let mut pattern = Pattern::default();
    for index in shards {
        pattern[index / 64] |= 1 << (index % 64);
    }
    pattern
}

/// A map with a limit. It drops the oldest value first.
#[derive(Debug)]
pub(crate) struct Cache<K, V> {
    state: Mutex<State<K, V>>,
}

#[derive(Debug)]
struct State<K, V> {
    values: HashMap<K, Arc<V>>,
    /// The keys with the sizes of their values, oldest first.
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
    /// The value for `key`. `build` makes it when the cache does not have it, and `size` tells its bytes. A `None` of
    /// `build` is not kept.
    ///
    /// `build` runs without the lock. Two threads may therefore build the same value, which is harmless.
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
            // The newest value stays, even when it is larger than the limit.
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

    /// No code of a caller runs under the lock, so the state is whole even when the lock is poisoned.
    fn lock(&self) -> MutexGuard<'_, State<K, V>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `build` runs once per key, both limits hold, the oldest value goes first, and the newest one always stays.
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

    /// A key without a value leaves nothing in the cache.
    #[test]
    fn a_failed_build_is_not_kept() {
        let cache = Cache::default();
        assert_eq!(cache.get(1, |_| 1, || None), None);
        assert_eq!(cache.get(1, |_| 1, || Some(2)).as_deref(), Some(&2));
    }

    #[test]
    fn a_pattern_tells_shards_apart() {
        assert_eq!(pattern([0, 63, 64, 255]), [1 << 63 | 1, 1, 0, 1 << 63]);
    }
}
