//! The shards of a block in a call that rebuilds some of them.

use crate::Error;

/// One shard of a block in a call of [`ReedSolomon::rebuild`].
///
/// [`ReedSolomon::rebuild`]: crate::ReedSolomon::rebuild
#[derive(Debug)]
pub enum Shard<'a> {
    /// The caller has the shard.
    Present(&'a [u8]),
    /// The caller lost the shard and wants its bytes here. The call writes over what the buffer holds.
    Wanted(&'a mut [u8]),
    /// The caller lost the shard and does not want it.
    Lost,
}

impl Shard<'_> {
    /// The bytes of the buffer, or `None` for a shard without one.
    pub(crate) fn size(&self) -> Option<usize> {
        match self {
            Shard::Present(bytes) => Some(bytes.len()),
            Shard::Wanted(bytes) => Some(bytes.len()),
            Shard::Lost => None,
        }
    }

    pub(crate) fn is_present(&self) -> bool {
        matches!(self, Shard::Present(_))
    }

    pub(crate) fn is_wanted(&self) -> bool {
        matches!(self, Shard::Wanted(_))
    }
}

/// Whether a shard of a list holds bytes. `None` and an empty shard both mean a shard the caller lost.
pub(crate) fn holds_bytes(shard: &Option<Vec<u8>>) -> bool {
    shard.as_ref().is_some_and(|bytes| !bytes.is_empty())
}

/// Gives every lost shard that `wanted` names `size` bytes of memory, and hands the list to `rebuild`. A lost
/// shard keeps the memory of an empty `Vec` that has the room.
///
/// A `rebuild` that fails leaves the lost shards lost.
pub(crate) fn fill_lost(
    shards: &mut [Option<Vec<u8>>],
    size: usize,
    wanted: impl Fn(usize) -> bool,
    rebuild: impl FnOnce(&mut [Shard]) -> Result<(), Error>,
) -> Result<(), Error> {
    let mut filled = Vec::new();
    let mut list: Vec<Shard> = Vec::with_capacity(shards.len());
    for (index, slot) in shards.iter_mut().enumerate() {
        if holds_bytes(slot) {
            list.push(Shard::Present(slot.as_deref().unwrap_or_default()));
            continue;
        }
        if !wanted(index) {
            list.push(Shard::Lost);
            continue;
        }
        filled.push((index, slot.is_none()));
        let bytes = slot.get_or_insert_default();
        if bytes.capacity() < size {
            *bytes = Vec::with_capacity(size);
        }
        bytes.resize(size, 0);
        list.push(Shard::Wanted(bytes));
    }
    let answer = rebuild(&mut list);
    if answer.is_err() {
        for (index, was_none) in filled {
            shards[index] = shards[index].take().filter(|_| !was_none);
            if let Some(bytes) = &mut shards[index] {
                bytes.clear();
            }
        }
    }
    answer
}
