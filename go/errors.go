package reedsolomon

import "errors"

// A caller compares an error with [errors.Is], because a method can wrap it in a longer text. The texts are those of
// upstream.
var (
	// ErrTooFewShards means that a list has the wrong length, or that too few shards are present for a rebuild.
	ErrTooFewShards = errors.New("too few shards given")

	// ErrShardNoData means that every shard is empty.
	ErrShardNoData = errors.New("no shard data")

	// ErrShardSize means that two shards differ in length.
	ErrShardSize = errors.New("shard sizes do not match")

	// ErrInvalidShardSize means that the length of a shard is not a multiple of [Extensions.ShardSizeMultiple], or that
	// a shard of [Extensions.DecodeIdx] has another length than the rest.
	ErrInvalidShardSize = errors.New("invalid shard size")

	// ErrInvShardNum means that a codec has no data shard or a negative count of parity shards, or that an index names
	// no data shard.
	ErrInvShardNum = errors.New("cannot create Encoder with less than one data shard or less than zero parity shards")

	// ErrMaxShardNum means that the shape has too many shards: more than 65536, or more than 256 for [NewStream]. The
	// text names 256 in both cases.
	ErrMaxShardNum = errors.New("cannot create Encoder with more than 256 data+parity shards")

	// ErrInvShardCombo means that a Leopard codec cannot code this pair of counts. The count of parity shards, rounded
	// up to a power of two, and the count of data shards must fit the field together: 256 or 65536.
	ErrInvShardCombo = errors.New("data and parity shard combination not supported by leopard encoder")

	// ErrNotSupported means that this codec does not have the method.
	ErrNotSupported = errors.New("operation not supported")

	// ErrInvalidInput means that an argument does not fit the call. The method describes when.
	ErrInvalidInput = errors.New("invalid input")

	// ErrShortData means that there is no data to split, or that the shards hold fewer bytes than the caller wants to
	// join.
	ErrShortData = errors.New("not enough data to fill the number of requested shards")

	// ErrReconstructRequired means that [Encoder.Join] needs a data shard that is missing. Rebuild it first.
	ErrReconstructRequired = errors.New("reconstruction required as one or more required data shards are nil")

	// ErrReconstructMismatch means that [StreamEncoder.Reconstruct] got a reader and a writer for the same shard.
	ErrReconstructMismatch = errors.New("valid shards and fill shards are mutually exclusive")
)

// errSingular means that the shards that are left do not determine the missing ones.
var errSingular = errors.New("matrix is singular")
