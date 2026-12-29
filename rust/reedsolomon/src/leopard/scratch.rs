//! The scratch memory of the transforms.
//!
//! A call takes one block of memory from the pool of its codec and hands it back when it is done, so
//! that a run of calls does not ask the system for the same memory again.

use std::sync::{Mutex, MutexGuard, PoisonError};

/// The alignment of every buffer, in bytes, which is the width of a cache line and of the widest vector
/// register.
const ALIGNMENT: usize = 64;

/// The most blocks that a pool keeps. A codec with more calls at the same time than that frees the
/// blocks of the rest.
const MAX_KEPT: usize = 8;

/// The blocks that the finished calls of one codec handed back.
#[derive(Debug, Default)]
pub(crate) struct ScratchPool {
    kept: Mutex<Vec<Vec<u8>>>,
}

impl ScratchPool {
    /// Takes the memory for `count` buffers of at most `width` bytes. The width is a multiple of the
    /// alignment. The buffers hold the bytes that an earlier call left in them.
    pub(crate) fn take(&self, count: usize, width: usize) -> Scratch {
        debug_assert_eq!(width % ALIGNMENT, 0);
        let needed = count * width + ALIGNMENT;
        let mut bytes = self.kept().pop().unwrap_or_default();
        if bytes.len() < needed {
            bytes = vec![0; needed];
        }
        Scratch {
            bytes,
            count,
            width,
        }
    }

    /// Keeps the memory of a finished call for the next one.
    pub(crate) fn put(&self, scratch: Scratch) {
        let mut kept = self.kept();
        if kept.len() < MAX_KEPT {
            kept.push(scratch.bytes);
        }
    }

    /// The kept blocks. A thread that panicked with the lock left whole blocks behind, so the lock
    /// stays usable.
    fn kept(&self) -> MutexGuard<'_, Vec<Vec<u8>>> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The scratch memory of one call.
#[derive(Debug)]
pub(crate) struct Scratch {
    bytes: Vec<u8>,
    count: usize,
    width: usize,
}

impl Scratch {
    /// The buffers of the call, cut to `width` bytes. Every buffer starts at an aligned address.
    pub(crate) fn buffers(&mut self, width: usize) -> impl Iterator<Item = &mut [u8]> + '_ {
        debug_assert!(width <= self.width);
        let gap = self.bytes.as_ptr().addr().wrapping_neg() % ALIGNMENT;
        self.bytes[gap..]
            .chunks_exact_mut(self.width)
            .take(self.count)
            .map(move |buffer| &mut buffer[..width])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block that served a large call serves a smaller one, with the right count of aligned buffers.
    #[test]
    fn a_kept_block_serves_calls_of_other_sizes() {
        let pool = ScratchPool::default();
        for (count, width) in [(3, 256), (5, 4096), (2, 64), (0, 64), (7, 128)] {
            let mut scratch = pool.take(count, width);
            let buffers: Vec<&mut [u8]> = scratch.buffers(width - 64 * (width / 128)).collect();
            assert_eq!(buffers.len(), count);
            for buffer in buffers {
                assert_eq!(buffer.as_ptr().addr() % ALIGNMENT, 0);
                assert_eq!(buffer.len(), width - 64 * (width / 128));
            }
            pool.put(scratch);
        }
        assert_eq!(pool.kept().len(), 1);
    }

    /// The pool stays small, however many calls run at the same time.
    #[test]
    fn the_pool_keeps_a_bounded_count_of_blocks() {
        let pool = ScratchPool::default();
        let blocks: Vec<Scratch> = (0..2 * MAX_KEPT).map(|_| pool.take(1, 64)).collect();
        for block in blocks {
            pool.put(block);
        }
        assert_eq!(pool.kept().len(), MAX_KEPT);
    }
}
