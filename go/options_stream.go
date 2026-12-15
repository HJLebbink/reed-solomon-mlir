package reedsolomon

// The options of the streaming encoder of [NewStream]. One option sets how many bytes one round of a
// call fills in every shard buffer. The others choose whether the shards of a round are gone through one
// at a time or by one goroutine each. A codec that is built with these options and used as an [Encoder]
// ignores them.

// streamSettings is what the options of this file choose for a streaming encoder. The zero value
// asks for nothing, which [NewStream] reads as a request for its own defaults.
type streamSettings struct {
	// blockSize is the number of bytes one round of a stream call fills in every shard buffer, or 0
	// where no option asked for one.
	blockSize int
	// concReads asks that the shards of one round be read by one goroutine each.
	concReads bool
	// concWrites asks that the shards of one round be written by one goroutine each.
	concWrites bool
}

// defaultStreamBlockSize is the number of bytes one round of a stream call fills in every shard
// buffer, where no option asked for another count.
const defaultStreamBlockSize = 4 << 20

// WithStreamBlockSize asks that a streaming encoder read and write n bytes of every shard at a
// time. The count decides how much memory one round of [StreamEncoder.Encode],
// [StreamEncoder.Verify] or [StreamEncoder.Reconstruct] needs. The count also decides how many
// blocks a stream of a given length is cut into. Where no option gives a count, a stream call reads
// a block as long as the shard length [WithAutoGoroutines] expects, or [defaultStreamBlockSize]
// where that option did not run either. A count of zero or less asks for that same default. The
// option is ignored by a codec that is used as an [Encoder].
func WithStreamBlockSize(n int) Option {
	return func(c *config) {
		c.stream.blockSize = n
	}
}

// WithConcurrentStreams asks that a streaming encoder hand every shard of one round its own
// goroutine. The encoder does this both when it reads the shard buffers of a round and when it
// writes them. [WithConcurrentStreamReads] and [WithConcurrentStreamWrites] choose the two one at a
// time. A reader or a writer that blocks then holds up only its own goroutine. Sequential is the
// default. The option is ignored by a codec that is used as an [Encoder].
func WithConcurrentStreams(enabled bool) Option {
	return func(c *config) {
		c.stream.concReads, c.stream.concWrites = enabled, enabled
	}
}

// WithConcurrentStreamReads asks that a streaming encoder read the shard buffers of one round with
// one goroutine per shard, so that a reader that blocks holds up only its own goroutine. Sequential
// is the default. The option is ignored by a codec that is used as an [Encoder].
func WithConcurrentStreamReads(enabled bool) Option {
	return func(c *config) {
		c.stream.concReads = enabled
	}
}

// WithConcurrentStreamWrites asks that a streaming encoder write the shard buffers of one round with
// one goroutine per shard, so that a writer that blocks holds up only its own goroutine. Sequential
// is the default. The option is ignored by a codec that is used as an [Encoder].
func WithConcurrentStreamWrites(enabled bool) Option {
	return func(c *config) {
		c.stream.concWrites = enabled
	}
}
