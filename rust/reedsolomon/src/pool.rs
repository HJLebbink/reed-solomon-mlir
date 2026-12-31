//! Keeps the scratch memory of finished calls, because fresh memory costs a page fault per page.

use crate::layout::AlignedShards;
use std::sync::{Mutex, MutexGuard, PoisonError};

#[derive(Debug)]
pub(crate) struct Pool {
    /// The most bytes to keep. Memory beyond that is freed.
    max_bytes: usize,
    kept: Mutex<Vec<AlignedShards>>,
}

impl Pool {
    pub(crate) fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            kept: Mutex::default(),
        }
    }

    /// Returns `count` shards of `each` bytes. They hold old bytes.
    pub(crate) fn take(&self, count: usize, each: usize) -> AlignedShards {
        // Allocating is slow, so the lock is free by then.
        let kept = self.kept().pop();
        match kept {
            Some(shards) => shards.reused(count, each),
            None => AlignedShards::new(count, each),
        }
    }

    /// Takes the memory of a finished call back.
    pub(crate) fn put(&self, shards: AlignedShards) {
        let mut kept = self.kept();
        let held: usize = kept.iter().map(AlignedShards::bytes).sum();
        if held.saturating_add(shards.bytes()) <= self.max_bytes {
            kept.push(shards);
        }
    }

    /// A panic cannot leave half a block in the list, so a poisoned lock does not matter.
    fn kept(&self) -> MutexGuard<'_, Vec<AlignedShards>> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Memory of a large call also serves a smaller one, and the shards are aligned again.
    #[test]
    fn a_kept_block_serves_calls_of_other_sizes() {
        let pool = Pool::new(1 << 20);
        for (count, each) in [(3, 256), (5, 16384), (2, 64), (0, 64), (7, 100)] {
            let mut shards = pool.take(count, each);
            let views = shards.shards_mut();
            assert_eq!(views.len(), count);
            for view in views {
                assert_eq!((view.as_ptr().addr() % 64, view.len()), (0, each));
            }
            pool.put(shards);
            assert_eq!(pool.kept().len(), 1);
        }
    }

    /// The limit holds for any count of calls.
    #[test]
    fn the_pool_keeps_a_bounded_count_of_bytes() {
        let block = AlignedShards::new(1, 64).bytes();
        let pool = Pool::new(3 * block);
        let blocks: Vec<AlignedShards> = (0..5).map(|_| pool.take(1, 64)).collect();
        for block in blocks {
            pool.put(block);
        }
        assert_eq!(pool.kept().len(), 3);
        let pool = Pool::new(block - 1);
        pool.put(pool.take(1, 64));
        assert!(pool.kept().is_empty());
    }
}
