//! Where the shards of a block lie in memory.
//!
//! An encode reads the same offset of every shard at the same time. When the distance between two shards is a multiple
//! of the page size, those bytes fall into the same cache sets and evict each other. A gap between the shards prevents
//! that. A shard that starts inside a cache line makes a kernel touch that line twice, so the parity shards also move
//! to the start of a line.

/// The distance at which two addresses share their sets in the first level cache.
const PAGE_SIZE: usize = 4096;

pub(crate) const CACHE_LINE: usize = 64;

/// The least shard length that gets a gap. All shards of a smaller block fit the cache together.
const MIN_PADDED: usize = 16 * 1024;

/// One page keeps two shards apart in the large caches, and one line in the first level cache.
const SHARD_PAD: usize = PAGE_SIZE + CACHE_LINE;

/// Whether `count` shards of `size` bytes without gaps would share their cache sets.
fn collide(count: usize, size: usize) -> bool {
    count > 1 && size >= MIN_PADDED && size.is_multiple_of(PAGE_SIZE)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Layout {
    data: usize,
    parity: usize,
    per_shard: usize,
    /// From the start of a data shard to the start of the next one.
    data_stride: usize,
    /// From the start of a parity shard to the start of the next one.
    parity_stride: usize,
    /// The gap between the data shards and the parity shards.
    head: usize,
}

impl Layout {
    /// The layouts of a block, the best first. The last one has no gaps. `misaligned` is the count of bytes from the
    /// end of the data shards to the next cache line. `spaced` allows the data shards to move.
    fn choices(
        data: usize,
        parity: usize,
        per_shard: usize,
        spaced: bool,
        misaligned: usize,
    ) -> impl Iterator<Item = Self> {
        let plain = Self {
            data,
            parity,
            per_shard,
            data_stride: per_shard,
            parity_stride: per_shard,
            head: 0,
        };
        let collide = collide(data + parity, per_shard);
        let padded = Self {
            parity_stride: per_shard + SHARD_PAD,
            head: SHARD_PAD + misaligned,
            ..plain
        };
        let all_padded = Self {
            data_stride: per_shard + SHARD_PAD,
            ..padded
        };
        let lined = Self {
            parity_stride: per_shard.next_multiple_of(CACHE_LINE),
            head: misaligned,
            ..plain
        };
        [
            (collide && spaced).then_some(all_padded),
            (collide && parity > 0).then_some(padded),
            (per_shard >= MIN_PADDED && parity > 0).then_some(lined),
            Some(plain),
        ]
        .into_iter()
        .flatten()
    }

    /// The best layout that fits in `buf`, or `None`.
    pub(crate) fn of(
        data: usize,
        parity: usize,
        per_shard: usize,
        spaced: bool,
        buf: &[u8],
    ) -> Option<Self> {
        let end_of_data = data.checked_mul(per_shard)?;
        let misaligned = buf.get(end_of_data..)?.as_ptr().align_offset(CACHE_LINE);
        Self::choices(data, parity, per_shard, spaced, misaligned)
            .find(|layout| layout.end().is_some_and(|end| end <= buf.len()))
    }

    /// The length of a buffer that has room for the best layout, wherever it starts. The sum saturates for a block that
    /// is larger than any memory.
    pub(crate) fn wanted_len(data: usize, parity: usize, per_shard: usize, spaced: bool) -> usize {
        Self::choices(data, parity, per_shard, spaced, CACHE_LINE - 1)
            .next()
            .and_then(|layout| layout.end())
            .unwrap_or(usize::MAX)
    }

    /// The end of the last data shard.
    fn data_end(&self) -> Option<usize> {
        let last = (self.data - 1).checked_mul(self.data_stride)?;
        last.checked_add(self.per_shard)
    }

    /// The end of the last shard, or `None` when that is no valid address.
    fn end(&self) -> Option<usize> {
        let data_end = self.data_end()?;
        if self.parity == 0 {
            return Some(data_end);
        }
        let last = (self.parity - 1).checked_mul(self.parity_stride)?;
        data_end
            .checked_add(self.head)?
            .checked_add(last)?
            .checked_add(self.per_shard)
    }

    /// Cuts the block into shards. [`Layout::of`] has checked that they fit. The data shards move where the layout says
    /// so, and all bytes that the block does not fill become zeros.
    pub(crate) fn cut<'a>(&self, buf: &'a mut [u8], block_len: usize) -> Vec<&'a mut [u8]> {
        let per_shard = self.per_shard;
        buf[block_len..self.data * per_shard].fill(0);
        if self.data_stride > per_shard {
            // The last shard moves first, so that none is overwritten before it moved.
            for index in (1..self.data).rev() {
                let from = index * per_shard;
                buf.copy_within(from..from + per_shard, index * self.data_stride);
            }
        }
        // This cannot overflow, because `end` returned a value.
        let data_end = (self.data - 1) * self.data_stride + per_shard;
        let (data, behind) = buf.split_at_mut(data_end);
        let data = data.chunks_mut(self.data_stride);
        let mut shards: Vec<&mut [u8]> = data.map(|chunk| &mut chunk[..per_shard]).collect();
        if self.parity > 0 {
            let parity = behind[self.head..].chunks_mut(self.parity_stride);
            for chunk in parity.take(self.parity) {
                let shard = &mut chunk[..per_shard];
                shard.fill(0);
                shards.push(shard);
            }
        }
        shards
    }
}

/// The shards of one block in one allocation. Every shard starts on a cache line, and large shards have gaps between
/// them. [`ReedSolomon::alloc_aligned`] builds it.
///
/// [`ReedSolomon::alloc_aligned`]: crate::ReedSolomon::alloc_aligned
#[derive(Debug)]
pub struct AlignedShards {
    buf: Vec<u8>,
    /// The distance from the start of `buf` to its first cache line.
    start: usize,
    stride: usize,
    each: usize,
    count: usize,
}

impl AlignedShards {
    /// Allocates `count` shards with `each` zeros.
    ///
    /// # Panics
    ///
    /// When they are larger than any memory.
    pub fn new(count: usize, each: usize) -> Self {
        Self::over(Vec::new(), count, each)
    }

    /// Uses the memory again for `count` shards of `each` bytes, or allocates when it is too small. The shards hold old
    /// bytes.
    pub(crate) fn reused(self, count: usize, each: usize) -> Self {
        Self::over(self.buf, count, each)
    }

    fn over(mut buf: Vec<u8>, count: usize, each: usize) -> Self {
        // A shard of 0 bytes still takes a line, so that the shards can be counted.
        let room = each.max(1).next_multiple_of(CACHE_LINE);
        let stride = room + if collide(count, room) { SHARD_PAD } else { 0 };
        let len = stride
            .checked_mul(count)
            .and_then(|len| len.checked_add(CACHE_LINE - 1))
            .expect("the shards pass the address space");
        if buf.len() < len {
            // Freeing first keeps the peak of memory low.
            drop(std::mem::take(&mut buf));
            buf = vec![0; len];
        }
        let start = buf.as_ptr().align_offset(CACHE_LINE);
        Self {
            buf,
            // `align_offset` may refuse to answer. The shards are then not aligned.
            start: if start < CACHE_LINE { start } else { 0 },
            stride,
            each,
            count,
        }
    }

    /// The size of the allocation, with the gaps.
    pub(crate) fn bytes(&self) -> usize {
        self.buf.len()
    }

    /// All shards, to read.
    pub fn shards(&self) -> Vec<&[u8]> {
        let chunks = self.buf[self.start..].chunks_exact(self.stride);
        let shards = chunks.take(self.count).map(|chunk| &chunk[..self.each]);
        shards.collect()
    }

    /// All shards, to write.
    pub fn shards_mut(&mut self) -> Vec<&mut [u8]> {
        self.heads_mut(self.each).collect()
    }

    /// The first `bytes` bytes of every shard.
    pub(crate) fn heads_mut(&mut self, bytes: usize) -> impl Iterator<Item = &mut [u8]> {
        assert!(bytes <= self.each, "a shard is shorter than its head");
        let chunks = self.buf[self.start..].chunks_exact_mut(self.stride);
        chunks
            .take(self.count)
            .map(move |chunk| &mut chunk[..bytes])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No two shards overlap, each starts on a cache line, and all bytes are zero.
    #[test]
    fn aligned_shards_start_on_a_cache_line_and_stay_apart() {
        for (count, each) in [(1, 0), (3, 1), (16, 4096), (16, 16384), (6, 87382)] {
            let mut block = AlignedShards::new(count, each);
            let mut shards = block.shards_mut();
            assert_eq!(shards.len(), count);
            for (index, shard) in shards.iter_mut().enumerate() {
                assert_eq!(shard.len(), each);
                assert_eq!(shard.as_ptr() as usize % CACHE_LINE, 0);
                assert!(shard.iter().all(|&byte| byte == 0));
                shard.fill(index as u8 + 1);
            }
            for (index, shard) in block.shards().iter().enumerate() {
                assert!(shard.iter().all(|&byte| byte == index as u8 + 1));
            }
        }
    }
}
