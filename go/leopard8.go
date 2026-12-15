package reedsolomon

import (
	"bytes"
	"io"
	"math/bits"
)

// The GF(2^8) Leopard codec: an encoder that codes parity with a fast Fourier transform over GF(2^8)
// instead of with a coding matrix.
//
// [newLeopardFF8] builds one shape and refuses a shape the transform cannot walk. A shape of p parity
// shards transforms in buffers of m, the least power of two at or above p, and covers the data shards
// in groups of m. A rebuild transforms in buffers of n. n is the least power of two at or above m plus
// the count of data shards. The two counts together stay inside the 256 elements of the field.
//
// A call walks the shard in ranges of [leo8Chunk] bytes and runs the whole transform over one range
// before the next. The bytes a butterfly writes in a range depend on the bytes of that range alone.
// Nothing a codec keeps decides a byte between calls. The state of a codec is the error locators of
// [leopardFF8.locators] and the allocator its calls take their scratch buffers from. An entry of the
// locators is keyed on the whole loss pattern of the rebuild that needed it.

// leo8TotalLimit is the largest count of data and parity shards together that a constructor looks at,
// past which the shape belongs to neither codec of the family.
const leo8TotalLimit = 65536

// leopardFF8 is the GF(2^8) Leopard codec of one shape. One value serves any number of goroutines.
type leopardFF8 struct {
	// dataShards is the number of data shards of the shape.
	dataShards int
	// parityShards is the number of parity shards of the shape.
	parityShards int
	// totalShards is the number of data and parity shards together.
	totalShards int
	// m is the transform size of Encode: the least power of two at or above the parity count.
	m int
	// groups is the count of data groups Encode transforms, each of at most m shards.
	groups int
	// n is the transform size of a rebuild: the least power of two at or above m plus the data shards.
	n int
	// locators holds the error locators this codec has already evaluated, or nil for a shape of more
	// than 64 shards, which keeps none.
	locators *leo8LocatorCache
	// workAlloc hands the buffers the transforms of a call work in.
	workAlloc WorkAllocator

	// kernels is the set of generated kernels the transforms of a call multiply with, or nil, which is
	// the sign to run the Go loops of leopard8_fft.go. The constructor picks the set from the
	// instruction set options of its caller and from the CPU this package runs on.
	kernels *leoKernelSet8

	// xors is the set of generated kernels the binary XOR of a call runs, or nil, which is the sign to
	// add two buffers with the loop of xor_kernel.go. The constructor picks the set from the instruction
	// set options of its caller and from the CPU this package runs on.
	xors *xorKernelSet
}

var (
	_ Encoder    = (*leopardFF8)(nil)
	_ Extensions = (*leopardFF8)(nil)
)

// newLeopardFF8 builds the GF(2^8) Leopard codec of a shape, or reports the error that says why the
// shape is not one it can walk. The scratch buffers of its calls come from alloc, or from the default
// allocator of this package where alloc is nil. A count of zero or less is [ErrInvShardNum], a pair
// that together goes past [leo8TotalLimit] is [ErrMaxShardNum], and a pair the skew table cannot cover
// is [ErrInvShardCombo].
//
// off names the instruction sets that the instruction set options of go/options_isa.go took away from
// this codec. The codec multiplies with the set of kernels that leoKernelOf8 answers for that mask, and
// it adds two buffers with the set that xorKernelOf answers for it.
func newLeopardFF8(data, parity int, alloc WorkAllocator, off isaMask) (*leopardFF8, error) {
	if data <= 0 || parity <= 0 {
		return nil, ErrInvShardNum
	}
	if data > leo8TotalLimit-parity {
		return nil, ErrMaxShardNum
	}
	m := leo8CeilPow2(parity)
	if m >= leo8Elements || data > leo8Elements-m {
		return nil, ErrInvShardCombo
	}
	if alloc == nil {
		alloc = new(defaultWorkAllocator)
	}
	leopard8InitConstants()
	leo8EnsureTabs()
	enc := &leopardFF8{
		dataShards:   data,
		parityShards: parity,
		totalShards:  data + parity,
		m:            m,
		groups:       (data + m - 1) / m,
		n:            leo8CeilPow2(m + data),
		workAlloc:    alloc,
		kernels:      leoKernelOf8(off),
		xors:         xorKernelOf(off),
	}
	if enc.totalShards <= leo8Elements/4 {
		enc.locators = newLeo8LocatorCache()
	}
	return enc, nil
}

// leo8CeilPow2 is the least power of two that is at least v.
func leo8CeilPow2(v int) int {
	if v <= 1 {
		return 1
	}
	return 1 << bits.Len(uint(v-1))
}

// groupCount is the count of data shards of group g. The shards of group g run from g*m to the lesser
// of the next multiple of m and the end of the block.
func (enc *leopardFF8) groupCount(g int) int {
	return min(enc.dataShards-g*enc.m, enc.m)
}

// DataShards is the number of data shards of the shape.
func (enc *leopardFF8) DataShards() int { return enc.dataShards }

// ParityShards is the number of parity shards of the shape.
func (enc *leopardFF8) ParityShards() int { return enc.parityShards }

// TotalShards is the number of data and parity shards together.
func (enc *leopardFF8) TotalShards() int { return enc.totalShards }

// ShardSizeMultiple is the count of bytes a shard length has to be a multiple of: the transform of
// this codec reads and writes a shard in units of [leo8Unit] bytes.
func (enc *leopardFF8) ShardSizeMultiple() int { return leo8Unit }

// AllocAligned allocates the shards of one block of the shape. Each shard holds each bytes. Each shard
// starts on an address that is a multiple of [alignStart] bytes, where the build can align.
func (enc *leopardFF8) AllocAligned(each int) [][]byte {
	return AllocAligned(enc.totalShards, each)
}

// blockSize is the shard length of a shard list, or the error that says the list is not one block of
// the shape. A list of the wrong count is [ErrTooFewShards], a list whose every shard is empty is
// [ErrShardNoData], and a shard of another length is [ErrShardSize]. Where empty names a shard a call
// is asked to rebuild, an empty shard is a shard that is missing and is allowed.
func (enc *leopardFF8) blockSize(shards [][]byte, empty bool) (int, error) {
	if len(shards) != enc.totalShards {
		return 0, ErrTooFewShards
	}
	size := 0
	for _, shard := range shards {
		if len(shard) > 0 {
			size = len(shard)
			break
		}
	}
	if size == 0 {
		return 0, ErrShardNoData
	}
	for _, shard := range shards {
		if len(shard) != size && !(empty && len(shard) == 0) {
			return 0, ErrShardSize
		}
	}
	return size, nil
}

// leo8WholeUnit reports whether a shard length is a multiple of the unit the transforms work in.
func leo8WholeUnit(size int) bool { return size&(leo8Unit-1) == 0 }

// Encode fills the parity shards of shards, which holds the data shards of one block followed by its
// parity shards. It reports [ErrTooFewShards], [ErrShardNoData], [ErrShardSize] or
// [ErrInvalidShardSize] for a block it will not code, and writes no byte of a block it refuses. The
// data shards are read only.
func (enc *leopardFF8) Encode(shards [][]byte) error {
	size, err := enc.blockSize(shards, false)
	if err != nil {
		return err
	}
	if !leo8WholeUnit(size) {
		return ErrInvalidShardSize
	}
	leopard8InitConstants()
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
	size, err := enc.blockSize(shards, false)
	if err != nil {
		return false, err
	}
	if !leo8WholeUnit(size) {
		return false, ErrInvalidShardSize
	}
	leopard8InitConstants()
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

// EncodeIdx reports [ErrNotSupported], which is all this codec says about it. The transform codes the
// parity of a whole block at once, and it has no way to add the parity of one data shard.
func (enc *leopardFF8) EncodeIdx(dataShard []byte, idx int, parity [][]byte) error {
	return ErrNotSupported
}

// Update reports [ErrNotSupported], which is all this codec says about it.
func (enc *leopardFF8) Update(shards [][]byte, newDatashards [][]byte) error {
	return ErrNotSupported
}

// DecodeIdx reports [ErrNotSupported], which is all this codec says about it.
func (enc *leopardFF8) DecodeIdx(dst [][]byte, expectInput []bool, input [][]byte) error {
	return ErrNotSupported
}

// Split cuts data into the data shards of the shape and returns them followed by the parity shards.
// Every shard has one length: the bytes of data over the data shards, rounded up to a multiple of
// [leo8Unit]. Every parity shard comes back zeroed, ready for [leopardFF8.Encode].
//
// Where the capacity of data reaches, the shards behind the block are cut out of that room, which
// copies nothing, and every byte past the block is cleared. [AllocAligned] gives memory of its own to
// the shards the room does not reach. The bytes of a block that is short of a whole shard go into the
// first of those shards. The data shards alias data, so the caller must keep data unchanged.
//
// Split reports [ErrShortData] when data holds no byte.
func (enc *leopardFF8) Split(data []byte) ([][]byte, error) {
	if len(data) == 0 {
		return nil, ErrShortData
	}
	per := leo8CeilUnit(len(data), enc.dataShards)
	room := data[:min(cap(data), per*enc.totalShards)]
	clear(room[len(data):])
	shards := make([][]byte, enc.totalShards)
	inRoom := len(room) / per
	for i := range inRoom {
		shards[i] = room[i*per : (i+1)*per : (i+1)*per]
	}
	if inRoom < enc.totalShards {
		own := AllocAligned(enc.totalShards-inRoom, per)
		if behind := inRoom * per; behind < len(data) {
			copy(own[0], room[behind:])
		}
		copy(shards[inRoom:], own)
	}
	return shards, nil
}

// leo8CeilUnit is the bytes one shard of a block of length bytes over the given count of data shards
// holds, rounded up to the unit the codec works in.
func leo8CeilUnit(length, data int) int {
	return alignUp((length+data-1)/data, leo8Unit)
}

// Join writes the block that the data shards of shards hold to dst, outSize bytes, and is the inverse
// of [leopardFF8.Split]. Only the first [leopardFF8.DataShards] shards of shards are read.
//
// Join reports [ErrTooFewShards] when the list holds fewer shards than the shape has data shards. Join
// reports [ErrReconstructRequired] for a data shard that the bytes it was asked for are missing from,
// and [ErrShortData] when the shards hold fewer than outSize bytes. A data shard behind the one the
// block ends in may be nil. The error dst reports on its first short write is the error of the call.
func (enc *leopardFF8) Join(dst io.Writer, shards [][]byte, outSize int) error {
	if len(shards) < enc.dataShards {
		return ErrTooFewShards
	}
	return joinShards(dst, shards[:enc.dataShards], outSize)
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
