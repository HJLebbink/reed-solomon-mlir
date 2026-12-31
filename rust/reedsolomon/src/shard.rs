use crate::Error;

/// One shard in a call of [`ReedSolomon::rebuild`].
///
/// [`ReedSolomon::rebuild`]: crate::ReedSolomon::rebuild
#[derive(Debug)]
pub enum Shard<'a> {
    /// The shard is here.
    Present(&'a [u8]),
    /// The shard is lost and should be rebuilt in this buffer. Its old bytes do not matter.
    Wanted(&'a mut [u8]),
    /// The shard is lost and nobody wants it.
    Lost,
}

impl Shard<'_> {
    /// `None` for a lost shard without a buffer.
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

/// Turns the list of a caller into one of [`Shard`]s and hands it to `rebuild`. `None` and an empty `Vec` are lost
/// shards. Those that `wanted` names get memory, and keep the memory of a `Vec` that has room.
///
/// The first shard that is not empty gives the length. `rebuild` checks the rest. When it fails, the lost shards are
/// lost again.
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
