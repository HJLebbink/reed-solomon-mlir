package reedsolomon

import (
	"bytes"
	"io"
	"math/bits"
)

// The Leopard codecs, which code a block with a fast Fourier transform instead of a coding matrix. One codec serves
// both fields of leopard_field.go. A shape of k data shards and p parity shards has two transform sizes:
//
//   - m, the least power of two that is at least p. An encode cuts the data shards into groups of m.
//   - n, the least power of two that is at least m + k. A rebuild transforms the whole block at once.
//
// An encode runs the inverse transform over every group, adds the groups together, and runs the forward transform over
// the sum. The first p buffers then hold the parity shards.
//
// A rebuild gives every shard a position: the parity shards start at position 0 and the data shards at position m. It
// multiplies each present shard by the factor of its position, runs the inverse transform, the formal derivative and
// the forward transform, and divides each lost shard by the factor of its position. The factors come from the error
// locator of the lost positions.
//
// A call walks the shards in chunks, so that its buffers stay in the cache. It runs on the goroutine of its caller.

const (
	// leoUnit is the smallest piece of a shard that a codec codes on its own.
	leoUnit = 64

	// leoTotalLimit is the count of elements of the larger field.
	leoTotalLimit = 65536

	// The buffers of a call hold one chunk per shard, which is at least this long.
	leoChunkMin = 1 << 10

	// leoNear is the size of all buffers together that keeps them in the caches of a core. A shape with too many shards
	// for that gets longer chunks, up to leoFar for all buffers, because the chunks would leave those caches anyway.
	leoNear = 256 << 10
	leoFar  = 4 << 20

	// leoRequest8 is what a codec of GF(2^8) asks from a [WorkAllocator] per buffer.
	leoRequest8 = 32 << 10
)

// leopard is safe for concurrent use.
type leopard[E leoElement] struct {
	leoCode[E]
	dataShards, parityShards, totalShards int
	// m and n are the transform sizes that the head of this file explains.
	m, n int
	// workAlloc is nil when the calls use their own memory.
	workAlloc WorkAllocator
	// locators is nil when [WithInversionCache] is off, and for a shape that a [shardPattern] cannot hold.
	locators *patternCache[[]E]
}

var (
	_ Encoder    = (*leopard[uint8])(nil)
	_ Extensions = (*leopard[uint8])(nil)
)

// newLeopard returns [ErrInvShardCombo] when the transforms of the shape need more elements than the field has. Each
// group of data shards uses m elements of its own, and the parity uses m more.
func newLeopard[E leoElement](field *leoField[E], data, parity int, cfg *config) (Encoder, error) {
	if data <= 0 || parity <= 0 {
		return nil, ErrInvShardNum
	}
	if data > leoTotalLimit-parity {
		return nil, ErrMaxShardNum
	}
	m := ceilPow2(parity)
	if data > 1<<field.bits-m {
		return nil, ErrInvShardCombo
	}
	enc := &leopard[E]{
		leoCode:    leoCodeOf(field, cfg.isaOff),
		dataShards: data, parityShards: parity, totalShards: data + parity,
		m: m, n: ceilPow2(m + data),
		workAlloc: cfg.workAlloc,
	}
	if cfg.inversionCache && enc.totalShards <= maxShards {
		enc.locators = newPatternCache[[]E](enc.n * field.bits / 8)
	}
	return enc, nil
}

// ceilPow2 rounds v, at least 1, up to a power of two.
func ceilPow2(v int) int {
	return 1 << bits.Len(uint(v-1))
}

// buffers fills the entries of call.bufs from the index first on, for a call on shards of size bytes. It returns the
// chunk, which is the length of the buffers.
//
// The allocator of a codec of GF(2^8) always gets a request for leoRequest8 bytes, because the length appears in the error
// for a wrong allocator, and that error has the text of upstream.
func (enc *leopard[E]) buffers(call *leoCall, first, size int) (chunk int, err error) {
	count := len(call.bufs)
	chunk = leoChunk(size, count)
	if enc.workAlloc == nil {
		call.cut(first, chunk)
		return chunk, nil
	}
	request := chunk
	if enc.bits == 8 {
		chunk, request = min(chunk, leoRequest8), leoRequest8
	}
	work, err := getWork(enc.workAlloc, count, request)
	if err != nil {
		return 0, err
	}
	call.alloc, call.work = enc.workAlloc, work
	for i := range call.bufs {
		call.bufs[i] = work[i][:chunk]
	}
	return chunk, nil
}

// leoChunk returns the bytes per shard that a call codes at a time. buffers is a power of two, so the chunk is a whole
// count of units.
func leoChunk(size, buffers int) int {
	chunk := leoNear / 2 / buffers
	if buffers*leoChunkMin > leoNear {
		chunk = leoFar / buffers
	}
	return min(size, max(leoChunkMin, chunk))
}

// A call that returns an error has written nothing.

func (enc *leopard[E]) Encode(shards [][]byte) error {
	_, err := enc.code(shards, false)
	return err
}

func (enc *leopard[E]) Verify(shards [][]byte) (bool, error) {
	return enc.code(shards, true)
}

// blockSize checks a list for Encode or Verify and returns the length of its shards.
func (enc *leopard[E]) blockSize(shards [][]byte) (int, error) {
	if len(shards) != enc.totalShards {
		return 0, ErrTooFewShards
	}
	if err := checkShards(shards, false); err != nil {
		return 0, err
	}
	size := len(shards[0])
	if size%leoUnit != 0 {
		return 0, ErrInvalidShardSize
	}
	return size, nil
}

// code computes the parity and writes it, or with check compares it with the parity that is there.
func (enc *leopard[E]) code(shards [][]byte, check bool) (bool, error) {
	size, err := enc.blockSize(shards)
	if err != nil {
		return false, err
	}
	data, parity, m := shards[:enc.dataShards], shards[enc.dataShards:], enc.m
	call := leoCallTake(2*m, m)
	defer call.put()
	// The transform of an encode runs in the parity shards themselves, which saves a copy.
	inPlace := len(parity)
	if check {
		inPlace = 0
	}
	chunk, err := enc.buffers(call, inPlace, size)
	if err != nil {
		return false, err
	}
	for i := range parity {
		call.wanted = append(call.wanted, i)
	}
	bufs, src := call.bufs, call.src
	sum, group := bufs[:m], bufs[m:]
	for start := 0; start < size; start += chunk {
		stop := min(start+chunk, size)
		if stop-start < chunk {
			for i, buf := range bufs[inPlace:] {
				bufs[inPlace+i] = buf[:stop-start]
			}
		}
		for i, shard := range parity[:inPlace] {
			sum[i] = shard[start:stop]
		}
		for from := 0; from < len(data); from += m {
			shards := data[from:min(from+m, len(data))]
			// The first group goes straight into the sum.
			into, add := group, sum
			if from == 0 {
				into, add = sum, nil
			}
			for i := range src {
				if i < len(shards) {
					src[i] = shards[i][start:stop]
				} else {
					clear(into[i])
					src[i] = into[i]
				}
			}
			// The window gives each group its own part of the skew table.
			enc.inverse(call, into, src, len(shards), from+m, add)
		}
		enc.forward(call, sum, call.wanted)
		if check {
			for i, shard := range parity {
				if !bytes.Equal(sum[i], shard[start:stop]) {
					return false, nil
				}
			}
		}
	}
	return true, nil
}

func (enc *leopard[E]) Reconstruct(shards [][]byte) error {
	return enc.reconstruct(shards, enc.totalShards)
}

func (enc *leopard[E]) ReconstructData(shards [][]byte) error {
	return enc.reconstruct(shards, enc.dataShards)
}

// A transform computes all shards at once, so a single one costs the same as all of them.
func (enc *leopard[E]) ReconstructSome(shards [][]byte, required []bool) error {
	if len(required) == enc.totalShards {
		return enc.Reconstruct(shards)
	}
	return enc.ReconstructData(shards)
}

// reconstruct rebuilds the missing shards below the index last.
func (enc *leopard[E]) reconstruct(shards [][]byte, last int) error {
	if len(shards) != enc.totalShards {
		return ErrTooFewShards
	}
	if err := checkShards(shards, true); err != nil {
		return err
	}
	size := shardSize(shards)
	// shardAt returns the index of the shard at a position, as the head of this file explains. The positions between the
	// parity shards and m have none.
	shardAt := func(position int) int {
		if position < enc.m {
			return enc.dataShards + position
		}
		return position - enc.m
	}
	// inputs and wanted are ordered by position. wanted holds the positions to rebuild.
	call := leoCallTake(enc.n, enc.n)
	defer call.put()
	inputs, wanted := call.src, call.wanted
	var lost shardPattern
	present, fresh := 0, 0
	end := enc.m + enc.dataShards
	for at := range end {
		i := shardAt(at)
		if i >= enc.totalShards {
			continue
		}
		if len(shards[i]) > 0 {
			inputs[at] = shards[i]
			present++
			continue
		}
		if enc.locators != nil {
			lost.add(i)
		}
		if i < last {
			wanted = append(wanted, at)
			if cap(shards[i]) < size {
				fresh++
			}
		}
	}
	call.wanted = wanted
	if len(wanted) == 0 {
		return nil
	}
	if present < enc.dataShards {
		return ErrTooFewShards
	}
	if size%leoUnit != 0 {
		return ErrInvalidShardSize
	}
	// An allocator can fail. Asking it before the first change to shards leaves the list as it was.
	chunk, err := enc.buffers(call, 0, size)
	if err != nil {
		return err
	}
	// The positions from end on hold zeros, which the codec knows, so they are not lost.
	factors, _ := enc.locators.get(lost, func() ([]E, error) {
		locator := make([]E, enc.n)
		for i, shard := range inputs[:end] {
			if shard == nil {
				locator[i] = 1
			}
		}
		enc.locator(locator)
		return locator, nil
	})
	own := AllocAligned(fresh, size)
	for _, at := range wanted {
		i := shardAt(at)
		if cap(shards[i]) >= size {
			shards[i] = shards[i][:size]
		} else {
			shards[i], own = own[0], own[1:]
		}
	}
	bufs := call.bufs
	for start := 0; start < size; start += chunk {
		stop := min(start+chunk, size)
		for i, shard := range inputs {
			bufs[i] = bufs[i][:stop-start]
			if shard != nil {
				enc.mul(bufs[i], shard[start:stop], factors[i], false)
			} else {
				clear(bufs[i])
			}
		}
		enc.inverse(call, bufs, bufs, end, 0, nil)
		enc.derivative(bufs)
		enc.forward(call, bufs, wanted)
		for _, at := range wanted {
			enc.mul(shards[shardAt(at)][start:stop], bufs[at], enc.order-factors[at], false)
		}
	}
	return nil
}

func (enc *leopard[E]) DataShards() int { return enc.dataShards }

func (enc *leopard[E]) ParityShards() int { return enc.parityShards }

func (enc *leopard[E]) TotalShards() int { return enc.totalShards }

func (enc *leopard[E]) ShardSizeMultiple() int { return leoUnit }

func (enc *leopard[E]) AllocAligned(each int) [][]byte {
	return AllocAligned(enc.totalShards, each)
}

// Split rounds the length of a shard up to a multiple of leoUnit.
func (enc *leopard[E]) Split(data []byte) ([][]byte, error) {
	if len(data) == 0 {
		return nil, ErrShortData
	}
	return cutBuffer(data, enc.totalShards, alignUp(ceilDiv(len(data), enc.dataShards), leoUnit)), nil
}

func (enc *leopard[E]) Join(dst io.Writer, shards [][]byte, outSize int) error {
	return joinShards(dst, shards, enc.dataShards, outSize)
}

// A transform needs the whole block at once, so the three calls for single shards have no fast form here.
func (enc *leopard[E]) EncodeIdx(dataShard []byte, idx int, parity [][]byte) error {
	return ErrNotSupported
}

func (enc *leopard[E]) Update(shards [][]byte, newDatashards [][]byte) error {
	return ErrNotSupported
}

func (enc *leopard[E]) DecodeIdx(dst [][]byte, expectInput []bool, input [][]byte) error {
	return ErrNotSupported
}
