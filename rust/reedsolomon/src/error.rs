//! The errors of the codec.

/// What went wrong in a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The caller asked for a codec with no data shard, or named a data shard that the shape lacks.
    InvalidShardCount,
    /// Data and parity shards together are more than the field of the codec holds: [`MAX_SHARDS`] for
    /// the matrix codec, and 65536 for the Leopard codec of GF(2^16).
    ///
    /// [`MAX_SHARDS`]: crate::MAX_SHARDS
    TooManyShards,
    /// The call got a different number of shards than the codec was built for, or too few shards
    /// are present to rebuild the ones that are missing.
    TooFewShards,
    /// Every shard of the call is empty, so there is no block to work on.
    NoShardData,
    /// The shards of the call are not all the same size.
    ShardSizeMismatch,
    /// The shard size is not a multiple of [`ReedSolomon::shard_size_multiple`].
    ///
    /// [`ReedSolomon::shard_size_multiple`]: crate::ReedSolomon::shard_size_multiple
    InvalidShardSize,
    /// The shards that are present do not determine the missing ones, because their part of the coding
    /// matrix cannot be inverted.
    SingularMatrix,
    /// A buffer is too short for what the call needs from it. See [`ReedSolomon::split_buffer_len`]
    /// for the length `split` needs, and [`Error::ShortData`] for a block that is short.
    ///
    /// [`ReedSolomon::split_buffer_len`]: crate::ReedSolomon::split_buffer_len
    BufferTooSmall,
    /// The block is empty, or the shards hold fewer bytes than the caller asked for.
    ShortData,
    /// A Leopard codec cannot code this combination of data and parity shards.
    UnsupportedShape,
    /// The codec cannot do what the caller asked for.
    NotSupported,
    /// An argument does not fit the call, such as a shard the shape has no place for.
    InvalidInput,
    /// A data shard that a join needs is empty, so a rebuild has to fill it first.
    ReconstructRequired,
    /// A caller named one shard both as one to read and as one to fill.
    ReconstructMismatch,
    /// The rows of [`Options::custom_matrix`] are fewer than the parity shards or shorter than the data
    /// shards.
    ///
    /// [`Options::custom_matrix`]: crate::Options::custom_matrix
    CustomMatrixTooSmall,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidShardCount => {
                "a codec needs a data shard, and the index of a data shard has to be in the shape"
            }
            Error::TooManyShards => "more data and parity shards than the codec can hold",
            Error::TooFewShards => "too few shards given",
            Error::NoShardData => "no shard data",
            Error::ShardSizeMismatch => "shard sizes do not match",
            Error::InvalidShardSize => "the shard size is not a multiple the codec can code",
            Error::SingularMatrix => "the shards that are present do not determine the block",
            Error::BufferTooSmall => "buffer is too small for the shards",
            Error::ShortData => "not enough data to fill the number of requested shards",
            Error::UnsupportedShape => {
                "the Leopard codec does not support this combination of data and parity shards"
            }
            Error::NotSupported => "the codec does not support this operation",
            Error::InvalidInput => "invalid input",
            Error::ReconstructRequired => {
                "a data shard that the call needs has to be rebuilt first"
            }
            Error::ReconstructMismatch => "a shard is both one to read and one to fill",
            Error::CustomMatrixTooSmall => "the custom matrix holds too few rows or columns",
        })
    }
}

impl std::error::Error for Error {}
