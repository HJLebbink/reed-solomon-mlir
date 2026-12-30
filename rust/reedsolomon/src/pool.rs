//! The memory that a codec uses again from call to call, so that a run of calls does not ask the system for the
//! same memory each time.

use crate::layout::AlignedShards;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// The blocks of memory that finished calls handed back.
#[derive(Debug)]
pub(crate) struct Pool {
    /// The most bytes that the pool keeps. The pool frees a block that would pass them.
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

    /// Takes the memory for `count` shards of `each` bytes. They hold what an earlier call left in them.
    pub(crate) fn take(&self, count: usize, each: usize) -> AlignedShards {
        // The lock is free before the memory is allocated.
        let kept = self.kept().pop();
        match kept {
            Some(shards) => shards.reused(count, each),
            None => AlignedShards::new(count, each),
        }
    }

    /// Keeps the memory of a finished call for the next one.
    pub(crate) fn put(&self, shards: AlignedShards) {
        let mut kept = self.kept();
        let held: usize = kept.iter().map(AlignedShards::bytes).sum();
        if held.saturating_add(shards.bytes()) <= self.max_bytes {
            kept.push(shards);
        }
    }

    /// The kept blocks. A thread that panicked with the lock left whole blocks behind, so the lock stays usable.
    fn kept(&self) -> MutexGuard<'_, Vec<AlignedShards>> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block that served a large call serves a smaller one, with the right count of aligned shards.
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

    /// The pool stays inside its bound, however many calls run at the same time.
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
