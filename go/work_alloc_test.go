package reedsolomon

import (
	"slices"
	"testing"
)

// countingAllocator knows which buffers are out.
type countingAllocator struct {
	calls int
	out   []*byte
}

func (a *countingAllocator) Get(n, size int) [][]byte {
	a.calls++
	work := block(n, 0, size, &xorshift{state: 0xD187})
	for _, buf := range work {
		a.out = append(a.out, &buf[0])
	}
	return work
}

func (a *countingAllocator) Put(work [][]byte) {
	for _, buf := range work {
		at := slices.Index(a.out, &buf[0])
		a.out = slices.Delete(a.out, at, at+1)
	}
}

// TestCallsHandTheirScratchBack fills the buffers with random bytes, which must not reach a result, and checks that
// every buffer comes back. The matrix codec must not ask for any.
func TestCallsHandTheirScratchBack(t *testing.T) {
	for _, c := range []struct {
		opt  Option
		uses bool
	}{{WithLeopardGF16(true), true}, {WithLeopardGF(true), true}, {WithLeopardGF(false), false}} {
		// With one parity shard the buffers are few, so the longest chunk must still fit what the codec asks for.
		for _, shape := range [][3]int{{60, 20, 4096}, {3, 1, leoNear / 2}} {
			data, parity, size := shape[0], shape[1], shape[2]
			alloc := &countingAllocator{}
			enc := mustNew(t, data, parity, c.opt, WithWorkAllocator(alloc))
			shards := codedBlock(t, enc, data, parity, size, 1)
			if ok, err := enc.Verify(shards); err != nil || !ok {
				t.Errorf("Verify refused its own block: %t, %v", ok, err)
			}
			if why := rebuildDiffers(enc, shards, data+parity-1); why != "" {
				t.Error(why)
			}
			if why := rebuildDiffers(enc, shards, 1); why != "" {
				t.Error(why)
			}
			if len(alloc.out) != 0 || (alloc.calls != 0) != c.uses {
				t.Errorf("%T took scratch %d times and kept %d buffers", enc, alloc.calls, len(alloc.out))
			}
		}
	}
}
