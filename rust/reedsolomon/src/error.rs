/// Why a call failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A codec needs a data shard, or a call named a data shard that the shape does not have.
    InvalidShardCount,
    /// The shape has too many shards. The limit is [`MAX_SHARDS`] for a matrix codec and 65536 for a Leopard codec.
    ///
    /// [`MAX_SHARDS`]: crate::MAX_SHARDS
    TooManyShards,
    /// A list has the wrong length, or too few shards are present for a rebuild.
    TooFewShards,
    /// Every shard is empty.
    NoShardData,
    /// Two shards differ in length.
    ShardSizeMismatch,
    /// The length of a shard is not a multiple of [`ReedSolomon::shard_size_multiple`].
    ///
    /// [`ReedSolomon::shard_size_multiple`]: crate::ReedSolomon::shard_size_multiple
    InvalidShardSize,
    /// The shards that are left do not determine the missing ones.
    SingularMatrix,
    /// A buffer is too short for the output. [`ReedSolomon::split_buffer_len`] returns the length for a split.
    ///
    /// [`ReedSolomon::split_buffer_len`]: crate::ReedSolomon::split_buffer_len
    BufferTooSmall,
    /// The block is empty, or the shards hold fewer bytes than the caller wants.
    ShortData,
    /// A Leopard codec cannot code this pair of counts. The count of parity shards, rounded up to a power of two, and
    /// the count of data shards must fit its field together: 256 or 65536.
    UnsupportedShape,
    /// This codec does not have the method.
    NotSupported,
    /// An argument does not fit the call. The method describes when.
    InvalidInput,
    /// A join needs a data shard that is missing. Rebuild it first.
    ReconstructRequired,
    /// A call got a reader and a writer for the same shard.
    ReconstructMismatch,
    /// A row or a coefficient is missing in [`Options::custom_matrix`].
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
