package reedsolomon

import "errors"

// The errors a call reports. A caller compares them with [errors.Is], because a method that names
// the shard or the length it stopped at joins its own text to one of these.
var (
	// ErrTooFewShards says that a call got another number of shards than the shape has, or that
	// too few shards hold a byte to rebuild the shards that are missing.
	ErrTooFewShards = errors.New("too few shards given")

	// ErrShardNoData says that every shard of the call is empty, so there is no block to work on.
	ErrShardNoData = errors.New("no shard data")

	// ErrShardSize says that the shards of the call are not all as long as the first one that
	// holds a byte.
	ErrShardSize = errors.New("shard sizes do not match")

	// ErrInvalidShardSize says that a shard does not hold the number of bytes the call needs from
	// it, which is what a shard of another length leaves a progressive decode with.
	ErrInvalidShardSize = errors.New("invalid shard size")

	// ErrInvShardNum says that a codec with no data shard, or with a negative count of parity
	// shards, cannot be built. It also says that [Encoder.EncodeIdx] named a data shard the shape
	// does not have.
	ErrInvShardNum = errors.New("cannot create Encoder with less than one data shard or less than zero parity shards")

	// ErrMaxShardNum says that data and parity shards together are more than the 256 elements of
	// the field, or that the two counts together overflow.
	ErrMaxShardNum = errors.New("cannot create Encoder with more than 256 data+parity shards")

	// ErrInvShardCombo says that the parity shard count and the data shard count of a shape are a
	// combination that a Leopard codec cannot code. The two Leopard codecs report it, and the matrix
	// codec never does.
	ErrInvShardCombo = errors.New("data and parity shard combination not supported by leopard encoder")

	// ErrNotSupported says that the codec cannot do what the caller asked for.
	ErrNotSupported = errors.New("operation not supported")

	// ErrInvalidInput says that a call was handed an argument that cannot be used. Such an argument is
	// a shard the shape has no place for, or a shard list whose length differs from the length the call
	// was told to expect.
	ErrInvalidInput = errors.New("invalid input")

	// ErrShortData says that the bytes a call was given do not fill what the call was asked for.
	// [Encoder.Split] can report it for an empty block. [Encoder.Join] can report it when the join has
	// fewer bytes than the number of bytes the caller told it to write.
	ErrShortData = errors.New("not enough data to fill the number of requested shards")

	// ErrReconstructRequired says that [Encoder.Join] found a data shard that holds nothing, so a
	// reconstruction has to fill it before the block can be joined.
	ErrReconstructRequired = errors.New("reconstruction required as one or more required data shards are nil")

	// ErrReconstructMismatch says that a streaming reader named a shard both as one it read and as one
	// it wants filled. Those are the two states a shard cannot hold at once.
	ErrReconstructMismatch = errors.New("valid shards and fill shards are mutually exclusive")
)

// errSingular says that the rows a reconstruction took cannot be inverted, so those shards do not
// determine the block.
var errSingular = errors.New("matrix is singular")
