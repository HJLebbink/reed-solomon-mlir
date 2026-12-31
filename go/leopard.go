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
	// leoUnit is the count of bytes that the length of a shard is a multiple of.
	leoUnit = 64

	// leoTotalLimit is the largest count of data and parity shards together that a constructor looks at.
	leoTotalLimit = 65536

	// leoChunk8 is the chunk of a codec of GF(2^8). leoChunkMin and leoChunkMax are the bounds of a chunk of GF(2^16),
	// and leoWorkSet is the count of bytes that the buffers of one pass should stay within.
	leoChunk8   = 32 << 10
	leoChunkMin = 1 << 12
	leoChunkMax = 1 << 16
	leoWorkSet  = 32 << 20
)

// leopard is the codec of one shape over the field whose elements are the values of E. One value serves any number of
// goroutines.
type leopard[E leoElement] struct {
	leoCode[E]
	dataShards, parityShards, totalShards int
	// m and n are the transform sizes of an encode and of a rebuild.
	m, n int
	// workAlloc hands out the buffers that the transforms of a call work in.
	workAlloc WorkAllocator
	// locators holds the error locators of earlier rebuilds by their lost shards. It is nil where the option turned
	// the cache off, or where a [shardPattern] does not hold the shards of the shape.
	locators *patternCache[[]E]
}

var (
	_ Encoder    = (*leopard[uint8])(nil)
	_ Extensions = (*leopard[uint8])(nil)
)

// newLeopard builds the codec of a shape over field, or returns the error that says why the codec cannot code it.
//
// A count of zero or less is [ErrInvShardNum], and a pair that together goes past [leoTotalLimit] is
// [ErrMaxShardNum]. Every group reads its skew entries from a window of its own, and the parity positions take a
// window too. A pair whose windows go past the field is [ErrInvShardCombo].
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
	if enc.workAlloc == nil {
		enc.workAlloc = new(defaultWorkAllocator)
	}
	if cfg.inversionCache && enc.totalShards <= maxShards {
		enc.locators = newPatternCache[[]E](enc.n * field.bits / 8)
	}
	return enc, nil
}

// ceilPow2 is v rounded up to a power of two, for a v of at least one.
func ceilPow2(v int) int {
	return 1 << bits.Len(uint(v-1))
}

// chunk is the count of bytes of a shard of size bytes that one pass over the given count of buffers works on, which
// is also the length of the buffers that a call asks its allocator for.
//
// The chunk of GF(2^8) is the same for every shard, because the error of an allocator that breaks its contract names
// the length, and upstream names this one.
func (enc *leopard[E]) chunk(size, buffers int) int {
	if enc.bits == 8 {
		return leoChunk8
	}
	return leoChunk(size, buffers)
}

// leoChunk is the chunk of GF(2^16), a whole count of units. It shrinks while the buffers of a pass are larger than
// [leoWorkSet], but not below [leoChunkMin]. The test divides the working set, because the product of the two
// arguments can pass the range of a 32-bit int.
func leoChunk(size, buffers int) int {
	chunk := min(size, leoChunkMax)
	for chunk > leoChunkMin && chunk > leoWorkSet/buffers {
		chunk = chunk / 2 &^ (leoUnit - 1)
	}
	return chunk
}

// The errors of a call are those that [Encoder] describes. A call that reports one writes no byte.

func (enc *leopard[E]) Encode(shards [][]byte) error {
	_, err := enc.code(shards, false)
	return err
}

func (enc *leopard[E]) Verify(shards [][]byte) (bool, error) {
	return enc.code(shards, true)
}

// blockSize is the shard length of a block to encode or to verify, or the error that says why the list is no block.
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

// code computes the parity of a block. It writes the parity shards, or, where check is true, reports whether they hold
// the parity already.
func (enc *leopard[E]) code(shards [][]byte, check bool) (bool, error) {
	size, err := enc.blockSize(shards)
	if err != nil {
		return false, err
	}
	data, parity, m := shards[:enc.dataShards], shards[enc.dataShards:], enc.m
	chunk := enc.chunk(size, 2*m)
	work, err := getWork(enc.workAlloc, 2*m, chunk)
	if err != nil {
		return false, err
	}
	defer enc.workAlloc.Put(work)
	bufs := make([][]byte, 2*m)
	sum, group := bufs[:m], bufs[m:]
	for start := 0; start < size; start += chunk {
		stop := min(start+chunk, size)
		for i := range bufs {
			bufs[i] = work[i][:stop-start]
		}
		if !check {
			// The parity shards are buffers of the sum, which spares a copy of them.
			for i, shard := range parity {
				sum[i] = shard[start:stop]
			}
		}
		for from := 0; from < len(data); from += m {
			shards := data[from:min(from+m, len(data))]
			into := group
			if from == 0 {
				into = sum
			}
			for i, buf := range into {
				if i < len(shards) {
					copy(buf, shards[i][start:stop])
				} else {
					clear(buf)
				}
			}
			// Every group reads a window of the skew table that no other group reads.
			enc.inverse(into, len(shards), from+m)
			if from > 0 {
				for i, buf := range group {
					xorSlices(enc.xors, sum[i], buf)
				}
			}
		}
		enc.forward(sum, len(parity))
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

// ReconstructSome looks only at the length of required, because the transforms reach the shards of a block together.
func (enc *leopard[E]) ReconstructSome(shards [][]byte, required []bool) error {
	if len(required) == enc.totalShards {
		return enc.Reconstruct(shards)
	}
	return enc.ReconstructData(shards)
}

// reconstruct rebuilds the missing shards of shards below the index last.
func (enc *leopard[E]) reconstruct(shards [][]byte, last int) error {
	if len(shards) != enc.totalShards {
		return ErrTooFewShards
	}
	if err := checkShards(shards, true); err != nil {
		return err
	}
	size := shardSize(shards)
	position := func(shard int) int {
		if shard < enc.dataShards {
			return enc.m + shard
		}
		return shard - enc.dataShards
	}
	// inputs holds the shard that enters the transform at each position.
	inputs := make([][]byte, enc.n)
	var missing []int
	var lost shardPattern
	present, fresh := 0, 0
	for i, shard := range shards {
		if len(shard) > 0 {
			inputs[position(i)] = shard
			present++
			continue
		}
		if enc.locators != nil {
			lost.add(i)
		}
		if i < last {
			missing = append(missing, i)
			if cap(shard) < size {
				fresh++
			}
		}
	}
	if len(missing) == 0 {
		return nil
	}
	if present < enc.dataShards {
		return ErrTooFewShards
	}
	if size%leoUnit != 0 {
		return ErrInvalidShardSize
	}
	// The allocator can fail. The buffers come before the first change to the list, so that a failed call leaves every
	// missing shard missing.
	chunk := enc.chunk(size, enc.n)
	work, err := getWork(enc.workAlloc, enc.n, chunk)
	if err != nil {
		return err
	}
	defer enc.workAlloc.Put(work)
	// The positions behind the data shards hold zeros that the codec knows, so they count as present.
	end := enc.m + enc.dataShards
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
	for _, i := range missing {
		if cap(shards[i]) >= size {
			shards[i] = shards[i][:size]
		} else {
			shards[i], own = own[0], own[1:]
		}
	}
	bufs := make([][]byte, enc.n)
	for start := 0; start < size; start += chunk {
		stop := min(start+chunk, size)
		for i, shard := range inputs {
			bufs[i] = work[i][:stop-start]
			if shard != nil {
				enc.pair(leoMul, bufs[i], shard[start:stop], factors[i])
			} else {
				clear(bufs[i])
			}
		}
		enc.inverse(bufs, end, 0)
		enc.derivative(bufs)
		enc.forward(bufs, end)
		for _, i := range missing {
			at := position(i)
			enc.pair(leoMul, shards[i][start:stop], bufs[at], enc.order-factors[at])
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

// Split makes a shard a multiple of [leoUnit] long. The shards behind the block come out of the room behind it, as far as
// that reaches. The bytes of a block that is short of a whole shard go into the first shard behind it.
func (enc *leopard[E]) Split(data []byte) ([][]byte, error) {
	if len(data) == 0 {
		return nil, ErrShortData
	}
	return cutBuffer(data, enc.totalShards, alignUp(ceilDiv(len(data), enc.dataShards), leoUnit)), nil
}

func (enc *leopard[E]) Join(dst io.Writer, shards [][]byte, outSize int) error {
	return joinShards(dst, shards, enc.dataShards, outSize)
}

// A transform codes the parity of a whole block at once, so the codec cannot add the parity of one data shard.
func (enc *leopard[E]) EncodeIdx(dataShard []byte, idx int, parity [][]byte) error {
	return ErrNotSupported
}

func (enc *leopard[E]) Update(shards [][]byte, newDatashards [][]byte) error {
	return ErrNotSupported
}

func (enc *leopard[E]) DecodeIdx(dst [][]byte, expectInput []bool, input [][]byte) error {
	return ErrNotSupported
}
