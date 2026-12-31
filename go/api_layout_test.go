package reedsolomon

import "bytes"

// Upstream puts no gaps between the shards of a Split, so the two buffers differ. This function takes the gaps out of
// the comparison, and checks instead that nothing behind the last shard was written.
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

// rsAPISplitLayout returns the end of the last shard in the buffer, and whether there is a gap between two shards.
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
			// Split allocated this shard, because the buffer was full.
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
