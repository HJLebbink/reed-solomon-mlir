package reedsolomon

// The options that name the codec [New] builds. A codec of the Leopard family codes a block with a
// fast Fourier transform instead of a coding matrix, which is what lets it reach past the 256
// elements of the field of eight bits, and it wants the shards of a block to be a whole count of the
// units its transform deals in. Where no option below names a codec, [New] takes the matrix codec for
// a shape of 256 shards or fewer and the GF(2^16) codec for a shape above that.

// The codecs the two Leopard options name, which the config field leopard holds.
const (
	// leopardAsNeeded is what no Leopard option asked for: the matrix codec of a shape of 256
	// shards or fewer, and the GF(2^16) codec of a shape above them.
	leopardAsNeeded byte = iota

	// leopardGF16 is the codec of GF(2^16), whatever the shard counts of the shape.
	leopardGF16

	// leopardGF8 is the codec of GF(2^8) for a shape of 256 shards or fewer, which is the field its
	// transform works in, and the codec of GF(2^16) for a shape above them.
	leopardGF8
)

// WithLeopardGF16 asks that the codec of a shape be the one of GF(2^16), which codes and rebuilds a
// block with a fast Fourier transform over that field. The transform holds the parity shards of a
// group of data shards in buffers at once, so the shape has to fit the group rule that
// [ErrInvShardCombo] names, and a shard of a block has to hold a whole count of 64 byte units, which
// is what [Encoder.ShardSizeMultiple] of the codec says.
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

// WithLeopardGF asks that the codec of a shape be a Leopard codec at any shard count: the one of
// GF(2^8) where data and parity shards together stay within the 256 elements of that field, and the
// one of GF(2^16) above them. A shard of a block has to hold a whole count of 64 byte units, which is
// what [Encoder.ShardSizeMultiple] of the codec says, and the two counts have to fit the group rule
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
