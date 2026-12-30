//! The places of the shards of one block in memory.
//!
//! The shards of a block share one buffer. A shard size that is a multiple of the page size puts the same
//! byte of every shard into the same sets of every cache, so those shards compete. A shard size that the
//! cache line does not divide starts most shards in the middle of a line, and a kernel then touches such
//! a line twice. The rules here move the shards of such blocks apart, which costs a few bytes of memory.

/// The page size that decides whether the shards of a block collide in the cache, in bytes.
const PAGE_SIZE: usize = 4096;

/// The bytes of a cache line, at which an aligned shard starts.
pub(crate) const CACHE_LINE: usize = 64;

/// The smallest shard size that moves shards apart, in bytes. Smaller shards of a block fit in the small
/// caches together.
const MIN_PADDED: usize = 16 * 1024;

/// The distance between two shards that would share their cache sets: one page, plus one cache line.
const SHARD_PAD: usize = PAGE_SIZE + CACHE_LINE;

/// Whether `count` shards of `size` bytes, each right behind the one before it, share their cache sets.
fn collide(count: usize, size: usize) -> bool {
    count > 1 && size >= MIN_PADDED && size.is_multiple_of(PAGE_SIZE)
}

/// Where the shards of one block start in a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Layout {
    data: usize,
    parity: usize,
    /// The bytes of one shard.
    per_shard: usize,
    /// The distance between the starts of two data shards.
    data_stride: usize,
    /// The distance between the starts of two parity shards.
    parity_stride: usize,
    /// The bytes between the last data shard and the first parity shard.
    head: usize,
}

impl Layout {
    /// The layouts of a block in the order of preference. `misaligned` is the bytes from the end of the
    /// data shards to the next cache line. With `spaced`, the data shards may move too. The last layout
    /// is the one that stores every shard back to back.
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
        let split_lines =
            data + parity > 1 && per_shard >= MIN_PADDED && !per_shard.is_multiple_of(CACHE_LINE);
        let padded = Self {
            parity_stride: per_shard + SHARD_PAD,
            head: SHARD_PAD,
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
            (split_lines && parity > 0).then_some(lined),
            Some(plain),
        ]
        .into_iter()
        .flatten()
    }

    /// The layout of a block in `buf`: the first choice that fits, or `None` where none does.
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

    /// The buffer length that gives a block its first choice, wherever the buffer starts. It saturates
    /// for a block that no address space holds.
    pub(crate) fn wanted_len(data: usize, parity: usize, per_shard: usize, spaced: bool) -> usize {
        Self::choices(data, parity, per_shard, spaced, CACHE_LINE - 1)
            .next()
            .and_then(|layout| layout.end())
            .unwrap_or(usize::MAX)
    }

    /// The byte behind the last data shard.
    fn data_end(&self) -> Option<usize> {
        let last = (self.data - 1).checked_mul(self.data_stride)?;
        last.checked_add(self.per_shard)
    }

    /// The byte behind the last shard, or `None` where it passes the address space.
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

    /// Cuts the block in the first `block_len` bytes of `buf` into its shards. The call moves the data
    /// shards where the layout asks for it. It zeroes the parity shards and the bytes of the data shards
    /// behind the block. [`Layout::of`] checked that the layout fits in `buf`.
    pub(crate) fn cut<'a>(&self, buf: &'a mut [u8], block_len: usize) -> Vec<&'a mut [u8]> {
        let per_shard = self.per_shard;
        buf[block_len..self.data * per_shard].fill(0);
        if self.data_stride > per_shard {
            // The highest shard moves first, so no shard is written over before its bytes have moved.
            for index in (1..self.data).rev() {
                let from = index * per_shard;
                buf.copy_within(from..from + per_shard, index * self.data_stride);
            }
        }
        // `end` proved that the block fits, so the end of its data shards fits a `usize`.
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

/// The shards of one block in memory of their own, zeroed, each of them on the start of a cache line.
///
/// [`ReedSolomon::alloc_aligned`] builds one for its shape. Shards that would compete for the same sets of
/// the cache lie a page apart.
///
/// [`ReedSolomon::alloc_aligned`]: crate::ReedSolomon::alloc_aligned
#[derive(Debug)]
pub struct AlignedShards {
    buf: Vec<u8>,
    /// The first byte of the first shard, which depends on the address of `buf`.
    start: usize,
    stride: usize,
    each: usize,
    count: usize,
}

impl AlignedShards {
    /// Allocates `count` shards of `each` bytes.
    ///
    /// # Panics
    ///
    /// When the shards together pass the address space.
    pub fn new(count: usize, each: usize) -> Self {
        Self::over(Vec::new(), count, each)
    }

    /// Lays `count` shards of `each` bytes over the memory of this block. They hold what the block held. A block
    /// that is too small gives way to a new one.
    pub(crate) fn reused(self, count: usize, each: usize) -> Self {
        Self::over(self.buf, count, each)
    }

    /// Lays the shards over `buf`, or over new memory where `buf` is too small.
    fn over(mut buf: Vec<u8>, count: usize, each: usize) -> Self {
        // A stride is never 0, so the shards of 0 bytes can be counted too.
        let room = each.max(1).next_multiple_of(CACHE_LINE);
        let stride = room + if collide(count, room) { SHARD_PAD } else { 0 };
        let len = stride
            .checked_mul(count)
            .and_then(|len| len.checked_add(CACHE_LINE - 1))
            .expect("the shards pass the address space");
        if buf.len() < len {
            // The old memory goes back before the new memory comes.
            drop(std::mem::take(&mut buf));
            buf = vec![0; len];
        }
        let start = buf.as_ptr().align_offset(CACHE_LINE);
        Self {
            buf,
            // An address without a cache line in reach leaves the shards unaligned.
            start: if start < CACHE_LINE { start } else { 0 },
            stride,
            each,
            count,
        }
    }

    /// The bytes of memory that the shards and the gaps between them take.
    pub(crate) fn bytes(&self) -> usize {
        self.buf.len()
    }

    /// The shards.
    pub fn shards(&self) -> Vec<&[u8]> {
        let chunks = self.buf[self.start..].chunks_exact(self.stride);
        let shards = chunks.take(self.count).map(|chunk| &chunk[..self.each]);
        shards.collect()
    }

    /// The shards, to write into.
    pub fn shards_mut(&mut self) -> Vec<&mut [u8]> {
        self.heads_mut(self.each).collect()
    }

    /// The first `bytes` bytes of every shard, to write into.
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

    /// Every shard of an allocation starts a cache line, holds zeros and overlaps no other shard.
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
