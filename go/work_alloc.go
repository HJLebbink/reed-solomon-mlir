package reedsolomon

import (
	"fmt"
	"sync"
)

// The scratch memory of the two Leopard codecs. A transform of one of these codecs holds a whole
// block of buffers at once. The transform walks a shard through the buffers chunk by chunk, so the
// buffers of a call match the chunk in width and the depth of the transform in count. The buffers are
// private to the call that took them. The call hands them back when that call returns, which keeps a
// run of encodes from asking the allocator for the block again per call.
//
// A caller that recycles buffers of its own, or that wants the buffers aligned by its own rules,
// names an allocator with [WithWorkAllocator]. The codecs of the matrix family keep no scratch of
// this kind and ignore the option.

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

// getWork takes n buffers of size bytes each from a. The buffers go straight into the kernels of a
// transform, and those kernels never look at a length. getWork therefore reports an allocator that
// breaks the contract of [WorkAllocator], instead of writing through it. A list that breaks the contract
// goes back to a before getWork returns the error.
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

// workFault reports how the list work breaks the contract of [WorkAllocator] for a call that asked for
// n buffers of size bytes. workFault answers nil where the list keeps the contract. The texts are those
// of upstream, which the records of leopard_api.bin compare byte for byte.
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

// defaultWorkAllocator is the allocator of a Leopard codec that no option named one for.
// defaultWorkAllocator keeps the lists of buffers that finished calls handed back. The next call of the
// same shape therefore takes its block from the pool and writes it again.
//
// The allocator keeps a buffer whenever the buffer is already as wide as the call wants. One pool
// can therefore serve the chunk widths of one codec instead of one pool per width. A list that is
// shorter than a call wants grows, and the allocator then allocates the buffers the grown list
// lacks. That is the only case where a call takes memory from the runtime rather than from the
// pool.
type defaultWorkAllocator struct {
	pool sync.Pool
}

// Get answers with n buffers of size bytes each, taking whatever a finished call left in the pool and
// allocating what the pool does not hold.
func (a *defaultWorkAllocator) Get(n, size int) [][]byte {
	work, _ := a.pool.Get().([][]byte)
	if cap(work) >= n {
		work = work[:n]
	} else {
		work = make([][]byte, n)
	}
	for i, buf := range work {
		if cap(buf) < size {
			work[i] = make([]byte, size)
			continue
		}
		work[i] = buf[:size]
	}
	return work
}

// Put takes back the buffers of a call that finished with them. The list is kept as it came, so the
// next call of the same shape finds the block where it left it.
func (a *defaultWorkAllocator) Put(work [][]byte) {
	if work == nil {
		return
	}
	a.pool.Put(work)
}
