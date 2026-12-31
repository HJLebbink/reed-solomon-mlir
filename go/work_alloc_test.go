package reedsolomon

import (
	"slices"
	"sync"
	"testing"
)

// countingAllocator is an allocator that knows the buffers it handed out.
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

// TestCallsHandTheirScratchBack codes, verifies and rebuilds with an allocator of the caller. The Leopard codecs take their
// scratch from it, with bytes in it, and hand every buffer back. The matrix codec does not ask it.
func TestCallsHandTheirScratchBack(t *testing.T) {
	for _, c := range []struct {
		opt  Option
		uses bool
	}{{WithLeopardGF16(true), true}, {WithLeopardGF(true), true}, {WithLeopardGF(false), false}} {
		alloc := &countingAllocator{}
		enc := mustNew(t, 60, 20, c.opt, WithWorkAllocator(alloc))
		shards := codedBlock(t, enc, 60, 20, 4096, 1)
		if ok, err := enc.Verify(shards); err != nil || !ok {
			t.Errorf("Verify refused its own block: %t, %v", ok, err)
		}
		if why := rebuildDiffers(enc, shards, 1, 60, 79); why != "" {
			t.Error(why)
		}
		if len(alloc.out) != 0 || (alloc.calls != 0) != c.uses {
			t.Errorf("%T took scratch %d times and kept %d buffers", enc, alloc.calls, len(alloc.out))
		}
	}
}

// TestDefaultWorkAllocatorServesManyGoroutines checks the count and the length of the buffers of the default allocator, which
// serves lists of every count and length from the ones it got back. Every goroutine owns the buffers it holds, which a run
// under the race detector checks.
func TestDefaultWorkAllocatorServesManyGoroutines(t *testing.T) {
	var pool defaultWorkAllocator
	var wg sync.WaitGroup
	for worker := range 8 {
		wg.Go(func() {
			for round := range 64 {
				n, size := 2+(worker+round)%5, 64*(1+(worker*3+round)%8)
				work := pool.Get(n, size)
				if len(work) != n {
					t.Errorf("a call for %d buffers got %d", n, len(work))
				}
				for _, buf := range work {
					if len(buf) != size {
						t.Errorf("a call for %d bytes got %d", size, len(buf))
					}
					buf[0] = byte(worker)
				}
				pool.Put(work)
			}
		})
	}
	wg.Wait()
	if raceDetectorOn {
		return
	}
	// A list that came back serves the next call.
	work := pool.Get(4, 1024)
	first := &work[0][0]
	pool.Put(work)
	if again := pool.Get(4, 1024); &again[0][0] != first {
		t.Error("the allocator dropped the buffers it got back")
	}
}
