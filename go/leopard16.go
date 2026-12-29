package reedsolomon

import (
	"bytes"
	"io"
	"math/bits"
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
	dataShards   int
	parityShards int
	totalShards  int

	// m is the size of the transform a group of data shards goes through. m is the least power of
	// two that holds the parity shards, and m is the count of scratch buffers an encode keeps.
	m int

	// n is the size of the transforms a rebuild runs. n is the least power of two that holds the
	// parity positions of m and the data positions of the block above them.
	n int

	// groups is the count of inverse transforms one encode runs, one per m data shards.
	groups int

	// limit is the count of data shards of the first group, and lastCount the count of a final group
	// that a whole transform does not fill.
	limit     int
	lastCount int

	// workAlloc hands the buffers the transforms of a call work in.
	workAlloc WorkAllocator

	// kernels is the set of generated kernels the transforms of a call multiply with, or nil, which
	// is the sign to multiply with the Go loops of leopard16_fft.go. New picks the set from the
	// instruction set options of its caller and from the CPU this package runs on.
	kernels *leoKernelSet16

	// xors is the set of generated kernels the binary XOR of a call runs, or nil, which is the sign to
	// add two buffers with the loop of xor_kernel.go. New picks the set from the instruction set
	// options of its caller and from the CPU this package runs on.
	xors *xorKernelSet
}

var (
	_ Encoder    = (*leopardFF16)(nil)
	_ Extensions = (*leopardFF16)(nil)
)

// newFF16 returns the codec of a shape of dataShards data and parityShards parity shards, or the
// error that says why the shape has no codec. The scratch buffers of its calls come from alloc, or
// from the default allocator of this package where alloc is nil. off names the instruction sets that
// the instruction set options of go/options_isa.go took away from this codec. The codec multiplies
// with the set of kernels those options left standing, which is leoKernelOf16.
//
// A shape needs at least one shard on each side. The two counts together must stay inside the
// field. The groups of m data shards must end inside the skew table. Group g reads its skew entries
// from the window that starts at (g+1) times m. The last group must therefore fit before the table
// runs out.
func newFF16(dataShards, parityShards int, alloc WorkAllocator, off isaMask) (*leopardFF16, error) {
	if dataShards <= 0 || parityShards <= 0 {
		return nil, ErrInvShardNum
	}
	if dataShards > order16 || parityShards > order16 || dataShards+parityShards > order16 {
		return nil, ErrMaxShardNum
	}
	m := leoNextPow2(parityShards)
	groups := ceilDiv(dataShards, m)
	if groups*m > order16-m {
		return nil, ErrInvShardCombo
	}
	if alloc == nil {
		alloc = new(defaultWorkAllocator)
	}
	initFF16()
	return &leopardFF16{
		dataShards:   dataShards,
		parityShards: parityShards,
		totalShards:  dataShards + parityShards,
		m:            m,
		n:            leoNextPow2(m + dataShards),
		groups:       groups,
		limit:        min(dataShards, m),
		lastCount:    dataShards % m,
		workAlloc:    alloc,
		kernels:      leoKernelOf16(off),
		xors:         xorKernelOf(off),
	}, nil
}

// DataShards is the count of data shards of the block the codec was built for.
func (enc *leopardFF16) DataShards() int { return enc.dataShards }

// ParityShards is the count of parity shards of the block the codec was built for.
func (enc *leopardFF16) ParityShards() int { return enc.parityShards }

// TotalShards is the count of shards of the block the codec was built for.
func (enc *leopardFF16) TotalShards() int { return enc.totalShards }

// ShardSizeMultiple is the count of bytes the size of a shard is a multiple of: the unit its elements
// are dealt in.
func (enc *leopardFF16) ShardSizeMultiple() int { return shardUnit16 }

// AllocAligned returns the total shard count of the codec as slices of each bytes, all cut out of
// one allocation. Every shard starts on an address that is a multiple of [shardUnit16], and the
// capacity of a shard is each rounded up to a whole unit. The spare bytes past the length of a shard
// are why a shard written past its end copies itself rather than its neighbor.
func (enc *leopardFF16) AllocAligned(each int) [][]byte {
	return cutBlock(enc.totalShards, each, alignUp(each, shardUnit16))
}

// Encode writes the parity shards of a block, which are the shards from the data shards on, and reads
// the data shards.
//
// Encode reports ErrTooFewShards when the list does not hold the shard count of the shape. Encode
// reports ErrShardNoData when every shard is empty, and ErrShardSize when a shard is of another
// length than the block. Encode reports ErrInvalidShardSize when that length is not a multiple of the
// unit the field works on.
func (enc *leopardFF16) Encode(shards [][]byte) error {
	if len(shards) != enc.totalShards {
		return ErrTooFewShards
	}
	if err := checkShards(shards, false); err != nil {
		return err
	}
	size := shardSize(shards)
	if size&(shardUnit16-1) != 0 {
		return ErrInvalidShardSize
	}
	_, err := enc.code(shards, size, false)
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
	if len(shards) != enc.totalShards {
		return false, ErrTooFewShards
	}
	if err := checkShards(shards, false); err != nil {
		return false, err
	}
	size := shardSize(shards)
	if size&(shardUnit16-1) != 0 {
		return false, ErrInvalidShardSize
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

// groupCount is the count of data shards of group g, which is a whole transform except for a final
// group the data shards do not fill.
func (enc *leopardFF16) groupCount(g int) int {
	if g == 0 {
		return enc.limit
	}
	if g == enc.groups-1 && enc.lastCount != 0 {
		return enc.lastCount
	}
	return enc.m
}

// Reconstruct fills the shards of a block that went missing, the data shards and the parity shards
// alike. A shard is missing where the list holds nothing.
//
// Reconstruct reports ErrTooFewShards when the list does not hold the shard count of the shape or
// holds fewer present shards than there are data shards. Reconstruct reports ErrShardNoData when
// every shard is empty, and ErrShardSize when a shard is of another length than the block. Reconstruct
// reports ErrInvalidShardSize when that length is not a multiple of the unit the field works on. A
// block that lost nothing is answered with no error and no write.
func (enc *leopardFF16) Reconstruct(shards [][]byte) error {
	return enc.reconstruct(shards, enc.totalShards)
}

// ReconstructData fills the data shards of a block that went missing and leaves a missing parity shard
// as empty as the caller handed it over.
func (enc *leopardFF16) ReconstructData(shards [][]byte) error {
	return enc.reconstruct(shards, enc.dataShards)
}

// ReconstructSome fills the shards a caller names as required. ReconstructSome looks only at the
// length of required: the whole shard count behaves as [leopardFF16.Reconstruct] and any other
// length as [leopardFF16.ReconstructData]. The transforms reach the shards of a block together.
func (enc *leopardFF16) ReconstructSome(shards [][]byte, required []bool) error {
	if len(required) == enc.totalShards {
		return enc.reconstruct(shards, enc.totalShards)
	}
	return enc.reconstruct(shards, enc.dataShards)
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
	lam := leoTakeLocator()
	defer leoPutLocator(lam)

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
			shards[i] = leoAllocShard(size)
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

// Split cuts a block into the shards of the shape. Every shard is a whole count of units long, the
// data shards hold the block with the last one padded with zeros, and the parity shards are zeros.
//
// Where the capacity of data reaches the whole layout of the block, the shards are that buffer. The
// bytes past the length of data are cleared of whatever the buffer held before. Where the capacity
// does not reach that layout, the shards the buffer holds stay in it. The rest of the shards are
// allocated, aligned, and given the bytes of a partial shard. The capacity of every shard is its
// length, so an append to one shard never writes into the next. Split reports ErrShortData when data
// holds no byte.
func (enc *leopardFF16) Split(data []byte) ([][]byte, error) {
	if len(data) == 0 {
		return nil, ErrShortData
	}
	per := alignUp(ceilDiv(len(data), enc.dataShards), shardUnit16)
	whole := per * enc.totalShards

	room := data[:min(cap(data), whole)]
	clear(room[len(data):])
	filled := len(room) / per

	shards := make([][]byte, enc.totalShards)
	for i := range filled {
		shards[i] = room[i*per : (i+1)*per : (i+1)*per]
	}
	if filled < enc.totalShards {
		own := cutBlock(enc.totalShards-filled, per, alignUp(per, shardUnit16))
		for j, shard := range own {
			i := filled + j
			shards[i] = shard
			// The bytes a shard of the buffer would have held are behind that buffer. That holds
			// when the caller's buffer is shorter than a whole shard of the block.
			if start := i * per; start < len(data) {
				copy(shard, data[start:])
			}
		}
	}
	return shards, nil
}

// Join writes the outSize bytes of the block the data shards of shards hold to dst, which is the
// inverse of [leopardFF16.Split] and reads only the first dataShards shards.
//
// Join reports ErrInvalidInput when outSize is negative. Join reports ErrTooFewShards when the list
// holds fewer shards than the shape has data shards. Join reports ErrReconstructRequired when a data shard that holds requested bytes is nil, and ErrShortData
// when the data shards together hold fewer than outSize bytes. The error dst reports on its first
// short write is the error of the call.
func (enc *leopardFF16) Join(dst io.Writer, shards [][]byte, outSize int) error {
	return joinShards(dst, shards, enc.dataShards, outSize)
}

// EncodeIdx reports ErrNotSupported: this codec codes a whole block at once, one shard at a time is
// not a call it carries.
func (enc *leopardFF16) EncodeIdx(dataShard []byte, idx int, parity [][]byte) error {
	return ErrNotSupported
}

// DecodeIdx reports ErrNotSupported, whatever the caller names.
func (enc *leopardFF16) DecodeIdx(dst [][]byte, expectInput []bool, input [][]byte) error {
	return ErrNotSupported
}

// Update reports ErrNotSupported, whatever the caller names.
func (enc *leopardFF16) Update(shards [][]byte, newDatashards [][]byte) error {
	return ErrNotSupported
}

// leoNextPow2 is v rounded up to a power of two, for a v of at least one.
func leoNextPow2(v int) int {
	return 1 << bits.Len(uint(v-1))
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

// leoAllocShard returns a buffer of size bytes that starts on an aligned address. leoAllocShard is
// the shape a shard of this codec is given whenever a call needs storage of its own.
func leoAllocShard(size int) []byte {
	return cutBlock(1, size, alignUp(size, shardUnit16))[0]
}

// leoLocPool carries the array the error locator of a rebuild is built in, which is one exponent per
// position of the field.
var leoLocPool = sync.Pool{New: func() any { return new([order16]ffe16) }}

// leoTakeLocator takes the array of exponents a rebuild builds its locator in.
func leoTakeLocator() *[order16]ffe16 {
	return leoLocPool.Get().(*[order16]ffe16)
}

// leoPutLocator hands the array of a locator back.
func leoPutLocator(a *[order16]ffe16) {
	leoLocPool.Put(a)
}
