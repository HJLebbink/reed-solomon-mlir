package reedsolomon

import (
	"fmt"
	"slices"
	"sync"
)

// The scratch memory of the two Leopard codecs. A transform walks a shard through a block of buffers, chunk by chunk.
// The buffers are private to the call that took them, and the call hands them back when it returns.

// WorkAllocator hands out and takes back the scratch buffers a Leopard call transforms in.
//
// Get has to answer with n buffers that each hold at least size bytes. A call writes every byte of
// those buffers, so a buffer may not carry bytes a caller wants kept. The buffers are the call's alone
// until the same call hands them back with Put. Put takes the list a Get answered with, or a part of
// that list, which is where a caller keeps buffers for the next call.
//
// One codec serves any count of goroutines, so Get and Put of one allocator can be called at the
// same time from several of them and have to stay correct.
type WorkAllocator interface {
	// Get answers with n buffers that each hold at least size bytes.
	Get(n, size int) [][]byte

	// Put takes back the buffers of a call that finished with them.
	Put(work [][]byte)
}

// WithWorkAllocator asks that the scratch buffers of a Leopard codec come from alloc instead of from
// the allocator this package keeps. The buffers of a call go to alloc.Get and back to alloc.Put, so a
// caller that recycles a block of buffers across its own shapes pays for the block once. The option
// says nothing about a codec of the matrix family, which codes in the shards of the caller and keeps
// no scratch of this kind.
func WithWorkAllocator(alloc WorkAllocator) Option {
	return func(c *config) {
		c.workAlloc = alloc
	}
}

// getWork takes n buffers of size bytes each from a. The kernels of a transform never look at a length, so getWork
// reports an allocator that breaks the contract of [WorkAllocator], and hands its list back first.
func getWork(a WorkAllocator, n, size int) ([][]byte, error) {
	work := a.Get(n, size)
	if len(work) > n {
		work = work[:n]
	}
	if err := workFault(work, n, size); err != nil {
		a.Put(work)
		return nil, err
	}
	return work, nil
}

// workFault reports how the list work breaks the contract of [WorkAllocator] for a call that asked for n buffers of size
// bytes. The texts are those of upstream, which the records of leopard_api.bin compare byte for byte.
func workFault(work [][]byte, n, size int) error {
	have := len(work)
	if have < n {
		return fmt.Errorf("%w: WorkAllocator returned %d buffers, need %d", ErrInvalidInput, have, n)
	}
	for i := range work {
		if got := len(work[i]); got < size {
			return fmt.Errorf("%w: WorkAllocator buffer %d has %d bytes, need %d", ErrInvalidInput, i, got, size)
		}
	}
	return nil
}

// defaultWorkAllocator is the allocator of a Leopard codec that no option named one for. It keeps the buffers that
// finished calls handed back. One pool serves all chunk widths of a codec, because a wide buffer serves a narrow
// chunk.
type defaultWorkAllocator struct {
	pool sync.Pool
}

func (a *defaultWorkAllocator) Get(n, size int) [][]byte {
	work, _ := a.pool.Get().([][]byte)
	if cap(work) < n {
		work = make([][]byte, n)
	}
	work = work[:n]
	for i, buf := range work {
		work[i] = slices.Grow(buf[:0], size)[:size]
	}
	return work
}

func (a *defaultWorkAllocator) Put(work [][]byte) {
	a.pool.Put(work)
}
