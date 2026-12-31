package reedsolomon

// streamSettings holds the options that only a [StreamEncoder] reads.
type streamSettings struct {
	// blockSize is the count of bytes per shard that one round reads, or 0 for the default.
	blockSize  int
	concReads  bool
	concWrites bool
}

const defaultStreamBlockSize = 4 << 20

// WithStreamBlockSize sets how many bytes of every shard a [StreamEncoder] holds in memory at a time. The default is
// the size of [WithAutoGoroutines], or 4 MiB without that option. An n of 0 asks for the default.
func WithStreamBlockSize(n int) Option {
	return func(c *config) {
		c.stream.blockSize = n
	}
}

// WithConcurrentStreams makes a [StreamEncoder] read and write all shards at the same time, one goroutine each. That
// helps when the shards are on different disks or connections. By default it goes through them one by one.
func WithConcurrentStreams(enabled bool) Option {
	return func(c *config) {
		c.stream.concReads, c.stream.concWrites = enabled, enabled
	}
}

// WithConcurrentStreamReads is the half of [WithConcurrentStreams] for reading.
func WithConcurrentStreamReads(enabled bool) Option {
	return func(c *config) {
		c.stream.concReads = enabled
	}
}

// WithConcurrentStreamWrites is the half of [WithConcurrentStreams] for writing.
func WithConcurrentStreamWrites(enabled bool) Option {
	return func(c *config) {
		c.stream.concWrites = enabled
	}
}
