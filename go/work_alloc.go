package reedsolomon

import (
	"fmt"
	"slices"
	"sync"
)

// WorkAllocator provides the scratch memory of the Leopard codecs. Its methods must be safe for concurrent use.
type WorkAllocator interface {
	// Get returns n buffers of at least size bytes. Their content does not matter. A call that gets fewer or shorter
	// buffers returns an error.
	Get(n, size int) [][]byte

	// Put takes the buffers back, all that Get returned or the first n of them. The codec does not use them afterwards.
	Put(work [][]byte)
}

// WithWorkAllocator makes a Leopard codec take its scratch memory from alloc. By default each codec has a pool of its
// own, so a shared allocator saves memory in a program with many codecs. The matrix codec ignores the option.
func WithWorkAllocator(alloc WorkAllocator) Option {
	return func(c *config) {
		c.workAlloc = alloc
	}
}

// getWork takes n buffers of size bytes from a and checks them, because the kernels would write behind a buffer that is
// too short.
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

// workFault describes what is wrong with the buffers, in the words of upstream.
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

// defaultWorkAllocator keeps the buffers of finished calls. A buffer that is too short for the next call grows.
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
