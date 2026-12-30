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

/// Gives every lost shard that `wanted` names the memory for its bytes, and hands the list to `rebuild`. `None` and
/// an empty shard both mean a lost shard. A lost shard keeps the memory of an empty `Vec` that has the room.
///
/// The first shard with bytes gives the size. `rebuild` checks the list, and a `rebuild` that fails leaves the lost
/// shards lost.
pub(crate) fn fill_lost(
    shards: &mut [Option<Vec<u8>>],
    wanted: impl Fn(usize) -> bool,
    rebuild: impl FnOnce(&mut [Shard]) -> Result<(), Error>,
) -> Result<(), Error> {
    let mut lengths = shards.iter().flatten().map(Vec::len);
    let size = lengths.find(|&length| length != 0).unwrap_or(0);
    let mut filled = Vec::new();
    let mut list: Vec<Shard> = Vec::with_capacity(shards.len());
    for (index, slot) in shards.iter_mut().enumerate() {
        let is_lost = slot.as_ref().is_none_or(Vec::is_empty);
        list.push(if !is_lost {
            Shard::Present(slot.as_deref().unwrap_or_default())
        } else if !wanted(index) {
            Shard::Lost
        } else {
            filled.push((index, slot.is_none()));
            let bytes = slot.get_or_insert_default();
            if bytes.capacity() < size {
                *bytes = vec![0; size];
            } else {
                bytes.resize(size, 0);
            }
            Shard::Wanted(bytes)
        });
    }
    let answer = rebuild(&mut list);
    if answer.is_err() {
        for (index, was_none) in filled {
            match &mut shards[index] {
                Some(bytes) if !was_none => bytes.clear(),
                slot => *slot = None,
            }
        }
    }
    answer
}
