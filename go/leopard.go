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

	// The buffers of a call hold one chunk per shard. The chunk of GF(2^16) depends on the shape and stays between the
	// two bounds. leoWorkSet is the size that all buffers together should not pass.
	leoChunk8   = 32 << 10
	leoChunkMin = 1 << 12
	leoChunkMax = 1 << 16
	leoWorkSet  = 32 << 20
)

// leopard is safe for concurrent use.
type leopard[E leoElement] struct {
	leoCode[E]
	dataShards, parityShards, totalShards int
	// m and n are the transform sizes that the head of this file explains.
	m, n      int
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
	if enc.workAlloc == nil {
		enc.workAlloc = new(defaultWorkAllocator)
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

// chunk returns the bytes per shard of one pass. For GF(2^8) it is always the same, because it appears in the error for
// a wrong [WorkAllocator], and that error has the text of upstream.
func (enc *leopard[E]) chunk(size, buffers int) int {
	if enc.bits == 8 {
		return leoChunk8
	}
	return leoChunk(size, buffers)
}

// leoChunk halves the chunk until the buffers fit leoWorkSet. It divides instead of multiplying, because the product
// can be too large for a 32-bit int.
func leoChunk(size, buffers int) int {
	chunk := min(size, leoChunkMax)
	for chunk > leoChunkMin && chunk > leoWorkSet/buffers {
		chunk = chunk / 2 &^ (leoUnit - 1)
	}
	return chunk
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
			// The transform runs in the parity shards themselves, which saves a copy.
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
			// The window gives each group its own part of the skew table.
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
	position := func(shard int) int {
		if shard < enc.dataShards {
			return enc.m + shard
		}
		return shard - enc.dataShards
	}
	// inputs is ordered by position, as the head of this file explains.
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
	// An allocator can fail. Asking it before the first change to shards leaves the list as it was.
	chunk := enc.chunk(size, enc.n)
	work, err := getWork(enc.workAlloc, enc.n, chunk)
	if err != nil {
		return err
	}
	defer enc.workAlloc.Put(work)
	// The positions from end on hold zeros, which the codec knows, so they are not lost.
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
