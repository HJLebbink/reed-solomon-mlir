package reedsolomon

import (
	"bytes"
	"sync"
)

// The Reed-Solomon codec that works over GF(2^16). The codec codes a block with a fast Fourier
// transform rather than with a matrix. The transform reaches past the 256 shards of the field of
// eight bits.
//
// A block of k data and p parity shards is coded in groups of m transforms, m being the least power
// of two that holds the parity shards. The inverse transform of one group turns its data shards into
// the buffers of a scratch block. The groups are added together, and the forward transform turns the
// scratch block into the parity shards. A rebuild marks the shards that went missing. The rebuild
// turns that pattern into an error locator with the Walsh transform of the logarithms and multiplies
// the shards that survived by the locator. It runs the two transforms with the derivative of the
// polynomial between them, and reads the shards that went missing back out of the buffers.
//
// Every call runs on the goroutine of its caller. The only state a codec holds besides its shape is
// the allocator of its scratch buffers, so one codec serves any count of callers. The buffers a
// call works in come from that allocator and are handed back when the call returns.

// The chunk a pass of a transform works on, in bytes. A chunk is a multiple of [shardUnit16] and
// never above a whole shard. The chunk is small enough that the buffers of one pass stay in the
// cache the block is sized for.
const (
	leoChunkMin = 1 << 12
	leoChunkMax = 1 << 16

	// leoWorkSet is the count of bytes of the work buffers of one pass that the chunk rule aims to
	// stay inside. The chunk rule shrinks a chunk below its maximum for a shape with many shards to
	// stay inside leoWorkSet.
	leoWorkSet = 32 << 20
)

// leopardFF16 is a codec of GF(2^16) shapes. Such a shape is a block whose parity count needs the
// field of 16 bits, or whose shard count is above what the field of eight bits reaches.
type leopardFF16 struct {
	leoShape
	// kernels is the set of generated kernels the transforms of a call multiply with, or nil, which
	// is the sign to multiply with the Go loops of leopard16_fft.go.
	kernels *leoKernelSet16
}

var (
	_ Encoder    = (*leopardFF16)(nil)
	_ Extensions = (*leopardFF16)(nil)
)

// newFF16 builds the GF(2^16) Leopard codec of a shape, or reports the error of [newLeoShape]. The codec
// multiplies with the set of kernels that leoKernelOf16 answers for off.
func newFF16(data, parity int, alloc WorkAllocator, off isaMask) (*leopardFF16, error) {
	shape, err := newLeoShape(data, parity, order16, alloc, off)
	if err != nil {
		return nil, err
	}
	initFF16()
	enc := &leopardFF16{leoShape: shape, kernels: leoKernelOf16(off)}
	enc.rebuild = enc.reconstruct
	return enc, nil
}

// Encode writes the parity shards of a block, which are the shards from the data shards on, and reads
// the data shards.
//
// Encode reports ErrTooFewShards when the list does not hold the shard count of the shape. Encode
// reports ErrShardNoData when every shard is empty, and ErrShardSize when a shard is of another
// length than the block. Encode reports ErrInvalidShardSize when that length is not a multiple of the
// unit the field works on.
func (enc *leopardFF16) Encode(shards [][]byte) error {
	size, err := enc.blockSize(shards)
	if err != nil {
		return err
	}
	_, err = enc.code(shards, size, false)
	return err
}

// Verify answers whether the parity shards of a block are the parity the data shards code to. The
// shards are read only.
//
// Verify reports ErrTooFewShards when the list does not hold the shard count of the shape. Verify
// reports ErrShardNoData when every shard is empty, and ErrShardSize when a shard is of another
// length than the block. Verify reports ErrInvalidShardSize when that length is not a multiple of the
// unit the field works on. A parity shard that does not match answers false with no error.
func (enc *leopardFF16) Verify(shards [][]byte) (bool, error) {
	size, err := enc.blockSize(shards)
	if err != nil {
		return false, err
	}
	return enc.code(shards, size, true)
}

// code runs the encode transforms of a block over one chunk of the shard at a time. The transforms
// are the inverse transform of every group of data shards into the scratch buffers and the forward
// transform out of them that yields the parity. The parity the transforms reach is written into the
// parity shards of the list, or compared with them and answered with a bool. The comparison is what
// Verify asks for.
func (enc *leopardFF16) code(shards [][]byte, size int, check bool) (bool, error) {
	k, p, m := enc.dataShards, enc.parityShards, enc.m
	chunk := leoChunk(size, 2*m)
	scratch, err := getWork(enc.workAlloc, m, chunk)
	if err != nil {
		return false, err
	}
	defer enc.workAlloc.Put(scratch)
	var extra [][]byte
	if enc.groups > 1 {
		extra, err = getWork(enc.workAlloc, m, chunk)
		if err != nil {
			return false, err
		}
		defer enc.workAlloc.Put(extra)
	}

	ok := true
	for start := 0; start < size; start += chunk {
		width := min(chunk, size-start)
		for g := range enc.groups {
			count := enc.groupCount(g)
			bufs := scratch
			if g > 0 {
				// A group above the first is transformed in buffers of its own and added into the
				// scratch block afterwards. The transform of a group reads its skew entries from a
				// window no other group shares.
				bufs = extra
			}
			base := g * m
			for j := range count {
				copy(bufs[j][:width], shards[base+j][start:start+width])
			}
			for j := count; j < m; j++ {
				clear(bufs[j][:width])
			}
			leoInverse16(enc.kernels, enc.xors, bufs, count, m, (g+1)*m, width)
			if g > 0 {
				for j := range m {
					xorSlices(enc.xors, scratch[j][:width], bufs[j][:width])
				}
			}
		}
		leoForward16(enc.kernels, enc.xors, scratch, p, m, 0, width)
		for i := range p {
			want := shards[k+i][start : start+width]
			if check {
				if !bytes.Equal(want, scratch[i][:width]) {
					ok = false
				}
				continue
			}
			copy(want, scratch[i][:width])
		}
	}
	return ok, nil
}

// reconstruct fills every shard before index last that the list holds nothing for, and leaves the
// shards behind that index alone. have names the shards that came in, and the shards the call fills
// are the ones below last that have does not name.
func (enc *leopardFF16) reconstruct(shards [][]byte, last int) error {
	k, p, t, m, n := enc.dataShards, enc.parityShards, enc.totalShards, enc.m, enc.n
	if len(shards) != t {
		return ErrTooFewShards
	}
	if err := checkShards(shards, true); err != nil {
		return err
	}

	have := make([]bool, t)
	present, dataPresent, lastData := 0, 0, -1
	for i, shard := range shards {
		if len(shard) != 0 {
			have[i] = true
			present++
			if i < k {
				dataPresent++
				lastData = i
			}
		}
	}
	switch {
	case present == t:
		return nil
	case last == k && dataPresent == k:
		return nil
	case present < k:
		return ErrTooFewShards
	}
	size := shardSize(shards)
	if size&(shardUnit16-1) != 0 {
		return ErrInvalidShardSize
	}

	// The inverse transform may stop at the position behind the last data shard that came in. The
	// buffers past it hold zeros for the whole transform, and a block of buffers that are all zeros
	// computes zeros again.
	inputLimit := p
	if lastData >= 0 {
		inputLimit = m + lastData + 1
	}

	chunk := leoChunk(size, n)
	bufs, err := getWork(enc.workAlloc, n, chunk)
	if err != nil {
		return err
	}
	defer enc.workAlloc.Put(bufs)
	lam := leoLocPool.Get().(*[order16]ffe16)
	defer leoLocPool.Put(lam)

	// The loss pattern marks the parity positions that are missing and the padding past the parity
	// shards, and the data positions that are missing.
	clear(lam[:])
	for i := range p {
		if !have[k+i] {
			lam[i] = 1
		}
	}
	for i := p; i < m; i++ {
		lam[i] = 1
	}
	for i := range k {
		if !have[i] {
			lam[m+i] = 1
		}
	}
	leoLocator16(lam[:], m+k)

	// The shards the call fills are given their storage before the first chunk, so that the chunk
	// loops write a shard that is as long as the block.
	var missing []int
	for i := range last {
		if have[i] {
			continue
		}
		if cap(shards[i]) >= size {
			shards[i] = shards[i][:size]
		} else {
			shards[i] = AllocAligned(1, size)[0]
		}
		missing = append(missing, i)
	}

	for start := 0; start < size; start += chunk {
		width := min(chunk, size-start)
		for i := range p {
			// The shards that came in enter the transform multiplied by their locator factor, and a
			// position with nothing to contribute is cleared.
			if have[k+i] {
				leoMul16To(enc.kernels, bufs[i], shards[k+i][start:start+width], lam[i], width)
			} else {
				clear(bufs[i][:width])
			}
		}
		for i := p; i < m; i++ {
			clear(bufs[i][:width])
		}
		for i := range k {
			if have[i] {
				leoMul16To(enc.kernels, bufs[m+i], shards[i][start:start+width], lam[m+i], width)
			} else {
				clear(bufs[m+i][:width])
			}
		}
		for i := m + k; i < n; i++ {
			clear(bufs[i][:width])
		}

		leoInverse16(enc.kernels, enc.xors, bufs, inputLimit, n, 0, width)
		leoDerivative(enc.xors, bufs, n, width)
		leoForward16(enc.kernels, enc.xors, bufs, m+k, n, 0, width)

		for _, i := range missing {
			pos := m + i
			if i >= k {
				pos = i - k
			}
			// The locator factor of a position that went missing names the multiplier 1, so this is
			// a copy for the shards of a block that lost data.
			leoMul16To(enc.kernels, shards[i][start:start+width], bufs[pos], q16-lam[pos], width)
		}
	}
	return nil
}

// leoChunk is the count of bytes of a shard one pass of a transform works on, for a shard of size
// bytes and a pass that holds buffers buffers deep. The chunk is a whole count of units and never
// more than a shard or more than the maximum. The chunk shrinks towards the minimum while the
// buffers of a pass reach past the working set the cache of the machine holds. The transforms work on
// whole units, so a halved chunk is rounded down to one. The test divides the working set, because the
// product of the two arguments can pass the range of a 32-bit int.
func leoChunk(size, buffers int) int {
	chunk := min(size, leoChunkMax) &^ (shardUnit16 - 1)
	for chunk > leoChunkMin && chunk > leoWorkSet/buffers {
		chunk = chunk / 2 &^ (shardUnit16 - 1)
	}
	return chunk
}

// leoLocPool carries the array the error locator of a rebuild is built in, which is one exponent per
// position of the field.
var leoLocPool = sync.Pool{New: func() any { return new([order16]ffe16) }}
