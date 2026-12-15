package reedsolomon

// The options that name the codec [New] builds. A codec of the Leopard family codes a block with a
// fast Fourier transform instead of a coding matrix. The transform is what lets the codec reach past
// the 256 elements of the field of eight bits. The codec wants the shards of a block to be a whole
// count of the units its transform deals in. Where no option below names a codec, [New] takes the
// matrix codec for a shape of 256 shards or fewer and the GF(2^16) codec for a shape above that.

// The codecs the two Leopard options name, which the config field leopard holds.
const (
	// leopardAsNeeded is what no Leopard option asked for: the matrix codec of a shape of 256
	// shards or fewer, and the GF(2^16) codec of a shape above them.
	leopardAsNeeded byte = iota

	// leopardGF16 is the codec of GF(2^16), whatever the shard counts of the shape.
	leopardGF16

	// leopardGF8 is the codec of GF(2^8) for a shape of 256 shards or fewer. GF(2^8) is the field
	// the transform of that codec works in. For a shape above 256 shards [New] takes the codec of
	// GF(2^16).
	leopardGF8
)

// WithLeopardGF16 asks that the codec of a shape be the one of GF(2^16), which codes and rebuilds a
// block with a fast Fourier transform over that field. The transform holds the parity shards of a
// group of data shards in buffers at once. The shape therefore has to fit the group rule that
// [ErrInvShardCombo] names. A shard of a block has to hold a whole count of 64 byte units, as
// [Encoder.ShardSizeMultiple] of the codec says.
//
// A shape without a parity shard has nothing to code, so the option asks for nothing there and [New]
// answers with the matrix codec. WithLeopardGF16 and [WithLeopardGF] write the same choice, so where
// a caller hands both, the one it hands last decides.
func WithLeopardGF16(enabled bool) Option {
	return func(c *config) {
		if enabled {
			c.leopard = leopardGF16
			return
		}
		c.leopard = leopardAsNeeded
	}
}

// WithLeopardGF asks that the codec of a shape be a Leopard codec at any shard count. The codec is
// the one of GF(2^8) where data and parity shards together stay within the 256 elements of that field,
// and the one of GF(2^16) above them. A shard of a block has to hold a whole count of 64 byte units,
// as [Encoder.ShardSizeMultiple] of the codec says. The two counts also have to fit the group rule
// that [ErrInvShardCombo] names.
//
// A shape without a parity shard has nothing to code, so the option asks for nothing there and [New]
// answers with the matrix codec. WithLeopardGF and [WithLeopardGF16] write the same choice, so where a
// caller hands both, the one it hands last decides.
func WithLeopardGF(enabled bool) Option {
	return func(c *config) {
		if enabled {
			c.leopard = leopardGF8
			return
		}
		c.leopard = leopardAsNeeded
	}
}
