package reedsolomon

// The values of [config.leopard].
const (
	// leopardAsNeeded takes a Leopard codec only for more than maxShards shards.
	leopardAsNeeded byte = iota
	leopardGF16

	// leopardGF8 falls back to GF(2^16) for more than maxShards shards.
	leopardGF8
)

// WithLeopardGF16 asks for the Leopard codec of GF(2^16), whatever the count of shards. Without it, [New] takes that
// codec only for more than 256 shards.
//
// A Leopard codec writes other parity bytes than the matrix codec, and the length of its shards must be a multiple of
// 64. The option has no effect without parity shards. The last one of WithLeopardGF16 and [WithLeopardGF] wins.
func WithLeopardGF16(enabled bool) Option {
	return func(c *config) {
		if enabled {
			c.leopard = leopardGF16
			return
		}
		c.leopard = leopardAsNeeded
	}
}

// WithLeopardGF asks for a Leopard codec: that of GF(2^8) up to 256 shards, and that of GF(2^16) above. The two codecs
// write different parity bytes.
//
// A Leopard codec writes other parity bytes than the matrix codec, and the length of its shards must be a multiple of
// 64. The option has no effect without parity shards. The last one of WithLeopardGF and [WithLeopardGF16] wins.
func WithLeopardGF(enabled bool) Option {
	return func(c *config) {
		if enabled {
			c.leopard = leopardGF8
			return
		}
		c.leopard = leopardAsNeeded
	}
}
