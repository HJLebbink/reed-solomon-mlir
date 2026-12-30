package reedsolomon

import "bytes"

// The GF(2^8) Leopard codec: an encoder that codes parity with a fast Fourier transform over GF(2^8)
// instead of with a coding matrix.
//
// A call walks the shard in ranges of [leo8Chunk] bytes and runs the whole transform over one range
// before the next. The bytes a butterfly writes in a range depend on the bytes of that range alone.
// Nothing a codec keeps decides a byte between calls. The state of a codec is the error locators of
// [leopardFF8.locators] and the allocator its calls take their scratch buffers from. An entry of the
// locators is keyed on the whole loss pattern of the rebuild that needed it.

// leopardFF8 is the GF(2^8) Leopard codec of one shape. One value serves any number of goroutines.
type leopardFF8 struct {
	leoShape
	// locators holds the error locators this codec has already evaluated, or nil for a shape of more
	// than 64 shards, which keeps none.
	locators *leo8LocatorCache
	// kernels is the set of generated kernels the transforms of a call multiply with, or nil, which is
	// the sign to run the Go loops of leopard8_fft.go.
	kernels *leoKernelSet8
}

var (
	_ Encoder    = (*leopardFF8)(nil)
	_ Extensions = (*leopardFF8)(nil)
)

// newLeopardFF8 builds the GF(2^8) Leopard codec of a shape, or reports the error of [newLeoShape]. The codec
// multiplies with the set of kernels that leoKernelOf8 answers for off.
func newLeopardFF8(data, parity int, alloc WorkAllocator, off isaMask) (*leopardFF8, error) {
	shape, err := newLeoShape(data, parity, leo8Elements, alloc, off)
	if err != nil {
		return nil, err
	}
	leopard8InitConstants()
	enc := &leopardFF8{leoShape: shape, kernels: leoKernelOf8(off)}
	enc.rebuild = enc.reconstruct
	if enc.totalShards <= leo8Elements/4 {
		enc.locators = newLeo8LocatorCache()
	}
	return enc, nil
}

// Encode fills the parity shards of shards, which holds the data shards of one block followed by its
// parity shards. It reports [ErrTooFewShards], [ErrShardNoData], [ErrShardSize] or
// [ErrInvalidShardSize] for a block it will not code, and writes no byte of a block it refuses. The
// data shards are read only.
func (enc *leopardFF8) Encode(shards [][]byte) error {
	size, err := enc.blockSize(shards)
	if err != nil {
		return err
	}
	data, parity := shards[:enc.dataShards], shards[enc.dataShards:]
	work, err := newLeo8Work(enc)
	if err != nil {
		return err
	}
	defer work.release()
	for start := 0; start < size; start += leo8Chunk {
		work.code(data, parity, start, min(start+leo8Chunk, size), start)
	}
	return nil
}

// Verify reports whether the parity shards of shards are the parity bytes of its data shards. It
// reports the errors of [leopardFF8.Encode] for a block it will not look at, and answers false with no
// error for a block whose parity does not match. No shard changes.
func (enc *leopardFF8) Verify(shards [][]byte) (bool, error) {
	size, err := enc.blockSize(shards)
	if err != nil {
		return false, err
	}
	data, given := shards[:enc.dataShards], shards[enc.dataShards:]
	work, err := newLeo8Work(enc)
	if err != nil {
		return false, err
	}
	defer work.release()
	check, err := getWork(enc.workAlloc, enc.parityShards, leo8Chunk)
	if err != nil {
		return false, err
	}
	defer enc.workAlloc.Put(check)
	for start := 0; start < size; start += leo8Chunk {
		stop := min(start+leo8Chunk, size)
		work.code(data, check, start, stop, 0)
		for i, coded := range work.scratch[:len(check)] {
			if !bytes.Equal(coded, given[i][start:stop]) {
				return false, nil
			}
		}
	}
	return true, nil
}

// leo8Work is the buffer set of one coding call: the buffers a data group transforms in, and the
// buffers the forward transform combines the groups into.
type leo8Work struct {
	enc     *leopardFF8
	scratch [][]byte
	group   [][]byte
	sources [][]byte
	pool    [][]byte
}

// newLeo8Work takes the buffers of one coding call from the allocator of the codec. The buffers are
// those the padding of the scratch block works in and those a data group transforms in. The scratch of
// the first parity shards positions is left to the caller per range. The inverse transform of the
// first group writes every scratch position before the forward transform reads one. A parity shard can
// therefore be its own scratch buffer.
func newLeo8Work(enc *leopardFF8) (*leo8Work, error) {
	pool, err := getWork(enc.workAlloc, 2*enc.m-enc.parityShards, leo8Chunk)
	if err != nil {
		return nil, err
	}
	return &leo8Work{
		enc:     enc,
		scratch: make([][]byte, enc.m),
		group:   make([][]byte, enc.m),
		sources: make([][]byte, enc.m),
		pool:    pool,
	}, nil
}

// release returns every buffer the call took.
func (work *leo8Work) release() {
	work.enc.workAlloc.Put(work.pool)
}

// code codes the parity of the bytes [start, stop) of the data shards into parity, from the byte
// offset into of every parity buffer on. The parity list holds one buffer per parity shard. A buffer
// may be the caller's parity shard itself, at the offset start, because the forward transform writes
// a parity position only where it has read it. A buffer may also hold one range only, at the offset 0.
func (work *leo8Work) code(data, parity [][]byte, start, stop, into int) {
	enc, m := work.enc, work.enc.m
	length := stop - start
	groupBase := m - enc.parityShards
	for i := range enc.parityShards {
		work.scratch[i] = parity[i][into : into+length]
	}
	for i := enc.parityShards; i < m; i++ {
		work.scratch[i] = work.pool[i-enc.parityShards][:length]
	}
	for i := range work.group {
		work.group[i] = work.pool[groupBase+i][:length]
	}
	zeros := leo8Zeros()[:length]
	for g := range enc.groups {
		count := enc.groupCount(g)
		for i := range work.sources[:count] {
			work.sources[i] = data[g*m+i][start:stop]
		}
		for i := count; i < m; i++ {
			work.sources[i] = zeros
		}
		// The first group transforms in the scratch itself, because the forward transform reads the
		// scratch and the inverse transform writes every position it leaves behind. The other groups
		// transform beside it and are added into it afterwards.
		buf := work.group
		if g == 0 {
			buf = work.scratch
		}
		for i := leo8ClearStart(count, m); i < m; i++ {
			clear(buf[i])
		}
		leo8Inverse(enc.kernels, enc.xors, buf, work.sources, m, count, (g+1)*m-1)
		if g > 0 {
			for i := range work.scratch {
				xorSlices(enc.xors, work.scratch[i], work.group[i])
			}
		}
	}
	leo8Forward(enc.kernels, enc.xors, work.scratch, m, enc.parityShards, -1)
}
