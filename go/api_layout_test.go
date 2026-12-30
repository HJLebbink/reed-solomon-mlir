package reedsolomon

import "bytes"

// Upstream lays the shards of a Split back to back, and this package lays some of them apart. No shard reaches the bytes
// of a gap. The buffer of such a Split is therefore compared by its own rule: the call writes no byte behind its layout.
func init() {
	rsAPIBufferOf = func(c rsAPICase, res rsAPIResult) []byte {
		end, padded := rsAPISplitLayout(res)
		if c.method != rsAPISplit || !padded {
			return res.buf
		}
		caller := rsAPISplitBuffer(c)
		block := len(caller)
		caller = caller[:cap(caller)]
		if !bytes.Equal(res.buf[end:], caller[end:]) {
			return nil
		}
		clear(caller[block:min((c.data+c.parity)*len(res.shards[0]), len(caller))])
		return caller
	}
}

// rsAPISplitLayout is the shape of the memory a Split took out of the buffer it was given. The first
// answer is the byte one past the last of its shards that sits in that buffer. The second answer
// says whether two of those shards are further apart than a shard is long. The second answer is the
// mark of the padding of strideGap, which puts a gap between shards that no shard hands out.
func rsAPISplitLayout(res rsAPIResult) (end int, padded bool) {
	if res.buf == nil || len(res.buf) == 0 {
		return 0, false
	}
	base := rsAPIPointer(res.buf[:1])
	shardSize := 0
	start := -1
	for _, shard := range res.shards {
		where := rsAPIPointer(shard)
		if where == 0 {
			continue
		}
		off := int(where - base)
		if off < 0 || off >= len(res.buf) {
			// A shard the call allocated for itself, which sits outside the buffer of the caller.
			continue
		}
		if start >= 0 && shardSize > 0 && off-start > shardSize {
			padded = true
		}
		start, shardSize = off, len(shard)
		if stop := off + cap(shard); stop > end {
			end = stop
		}
	}
	return end, padded
}
