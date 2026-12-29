package reedsolomon

import "sync"

// The rebuild of the GF(2^8) Leopard codec: the error locator and the transforms between the
// shards a reader still has and the shards it lost. The last steps are the two writes that hand the
// answer back.
//
// A lost shard is a root of the error locator. The locator carries one multiply factor per position of
// the rebuild transform. The parity positions come first, then the data positions. The count of parity
// positions past the real parity count is padding. The rebuild multiplies every shard a reader still
// has by its factor and then runs the two transforms. The transforms leave each lost shard in the
// buffer of its own position, again multiplied by the factor of that position. The call undoes that
// last multiply as it writes the shard out.
//
// The factors depend on the shape and on which shards are missing alone, so a codec keeps the locators
// it has evaluated. The key holds every lost shard of the call, data and parity both, and the mode of
// the call. The mode is what tells two data-only rebuilds that lost different parity shards apart. A
// key of the data losses alone would join those two calls on one entry and hand the second the factors
// of the first. The bytes such a call writes would then be those of a block that lost other shards.

// leo8Words is the count of words the loss pattern of one shape fits in.
const leo8Words = leo8Elements / 64

// leo8Locator is the error locator of one loss pattern: the multiply row index of every position of the
// rebuild transform.
type leo8Locator [leo8Elements]byte

// leo8LossKey names one rebuild of one shape: which shards were missing, and whether the call also
// rebuilt parity shards. Both halves of the pattern belong in the key, because the factors of the data
// positions depend on the lost parity shards too.
type leo8LossKey struct {
	lost      [leo8Words]uint64
	parityToo bool
}

// leo8LocatorCache holds the locators one codec has evaluated, at most [maxCachePatterns] of them. One
// cache serves any number of goroutines: the lock covers the map, and an entry is read only once stored.
type leo8LocatorCache struct {
	mu        sync.Mutex
	byPattern map[leo8LossKey]leo8Locator
}

// newLeo8LocatorCache returns the empty cache of one codec.
func newLeo8LocatorCache() *leo8LocatorCache {
	return &leo8LocatorCache{byPattern: make(map[leo8LossKey]leo8Locator)}
}

// locator returns the locator of the pattern key, evaluating it where the cache holds none. A full cache
// starts over empty, because one locator costs about as much to evaluate as a few kilobytes to code.
func (c *leo8LocatorCache) locator(enc *leopardFF8, key leo8LossKey, lost []bool) leo8Locator {
	c.mu.Lock()
	cached, held := c.byPattern[key]
	c.mu.Unlock()
	if held {
		return cached
	}
	built := buildLeo8Locator(enc, lost)
	c.mu.Lock()
	if len(c.byPattern) >= maxCachePatterns {
		clear(c.byPattern)
	}
	c.byPattern[key] = built
	c.mu.Unlock()
	return built
}

// buildLeo8Locator evaluates the error locator of a loss pattern, which lost names by shard index. The
// pattern is spread over the positions of the rebuild transform, one entry per position, with the padding
// past the real parity shards always lost. Two Walsh-Hadamard transforms around a multiply by
// [leo8LogWalsh] turn it into the factors.
func buildLeo8Locator(enc *leopardFF8, lost []bool) leo8Locator {
	m, k, p := enc.m, enc.dataShards, enc.parityShards
	var pattern [leo8Elements]byte
	for i := range p {
		if lost[enc.totalShards-p+i] {
			pattern[i] = 1
		}
	}
	for i := p; i < m; i++ {
		pattern[i] = 1
	}
	for i := range k {
		if lost[i] {
			pattern[m+i] = 1
		}
	}
	var product [leo8Elements]byte
	leo8WalshTransform(pattern[:], m+k)
	for i, entry := range pattern {
		product[i] = byte(uint32(entry) * uint32(leopard8LogWalsh[i]) % leo8Cycle)
	}
	var locator leo8Locator
	copy(locator[:], product[:])
	leo8WalshTransform(locator[:], leo8Elements)
	return locator
}

// leo8LossPattern is the cache key of a loss pattern. The key holds one bit per shard of the shape that
// is missing, and the sign of a call that rebuilds parity shards as well.
func leo8LossPattern(lost []bool, parityToo bool) leo8LossKey {
	key := leo8LossKey{parityToo: parityToo}
	for i, missing := range lost {
		if missing {
			key.lost[i/64] |= 1 << (i % 64)
		}
	}
	return key
}

// Reconstruct rebuilds every shard of shards that is missing, data shards and parity shards both. A
// shard is missing where it holds no byte. A shard the call rebuilds keeps the memory it already has
// when that reaches a whole shard, and takes new memory otherwise. The shards that are present do not
// change, and their bytes are not checked.
func (enc *leopardFF8) Reconstruct(shards [][]byte) error {
	return enc.reconstruct(shards, enc.totalShards)
}

// ReconstructData rebuilds the missing data shards of shards and leaves a missing parity shard empty,
// which is what a reader that only wants the object needs. The rules for the memory of a rebuilt shard
// are those of [leopardFF8.Reconstruct].
func (enc *leopardFF8) ReconstructData(shards [][]byte) error {
	return enc.reconstruct(shards, enc.dataShards)
}

// ReconstructSome rebuilds the missing shards of shards that required names, and leaves every other
// missing shard empty. A required list as long as the shape behaves as [leopardFF8.Reconstruct] and one
// of any other length as [leopardFF8.ReconstructData]; the values inside it are never read.
func (enc *leopardFF8) ReconstructSome(shards [][]byte, required []bool) error {
	if len(required) == enc.totalShards {
		return enc.reconstruct(shards, enc.totalShards)
	}
	return enc.reconstruct(shards, enc.dataShards)
}

// reconstruct rebuilds the missing shards of shards below last. last is the total shard count for a call
// that rebuilds parity too, and the data shard count for one that leaves a missing parity shard empty.
//
// The checks run in the order the three calls share. The count of shards comes first, then the sizes of
// the shards, then whether there is anything to do. Whether enough shards are present to rebuild from
// comes next, and the shard size last. Whether a shard is missing is decided from the list as the call
// found it, so a shard the call allocates is never taken for one a reader handed over.
func (enc *leopardFF8) reconstruct(shards [][]byte, last int) error {
	size, err := enc.blockSize(shards, true)
	if err != nil {
		return err
	}
	lost := make([]bool, enc.totalShards)
	present := 0
	dataLost := false
	for i, shard := range shards {
		if len(shard) > 0 {
			present++
			continue
		}
		lost[i] = true
		dataLost = dataLost || i < enc.dataShards
	}
	if present == enc.totalShards {
		return nil
	}
	if last < enc.totalShards && !dataLost {
		return nil
	}
	if present < enc.dataShards {
		return ErrTooFewShards
	}
	if !leo8WholeUnit(size) {
		return ErrInvalidShardSize
	}
	leopard8InitConstants()
	var locator leo8Locator
	if enc.locators != nil {
		locator = enc.locators.locator(enc, leo8LossPattern(lost, last == enc.totalShards), lost)
	} else {
		locator = buildLeo8Locator(enc, lost)
	}
	// The shards to fill, and the memory of each of them, decided before any buffer is written. A shard
	// that already reaches a whole shard is lengthened into its own memory; the rest take new memory.
	positions := make([]int, 0, last)
	fresh := 0
	for i := range last {
		if !lost[i] {
			continue
		}
		positions = append(positions, i)
		if cap(shards[i]) < size {
			fresh++
		}
	}
	if len(positions) == 0 {
		return nil
	}
	// The allocator of the caller can fail. The buffers therefore come before the first change to the
	// list, so that a failed call leaves every missing shard missing.
	work, err := newLeo8Rebuild(enc)
	if err != nil {
		return err
	}
	defer work.release()
	own := AllocAligned(fresh, size)
	for _, i := range positions {
		if cap(shards[i]) >= size {
			shards[i] = shards[i][:size]
			continue
		}
		shards[i], own = own[0], own[1:]
	}
	for start := 0; start < size; start += leo8Chunk {
		work.run(shards, lost, locator, positions, start, min(start+leo8Chunk, size))
	}
	return nil
}

// leo8Rebuild is the buffer set of one rebuild call: one buffer per position of the transform.
type leo8Rebuild struct {
	enc  *leopardFF8
	buf  [][]byte
	take [][]byte
}

// newLeo8Rebuild takes the buffers of one rebuild call from the allocator of the codec.
func newLeo8Rebuild(enc *leopardFF8) (*leo8Rebuild, error) {
	take, err := getWork(enc.workAlloc, enc.n, leo8Chunk)
	if err != nil {
		return nil, err
	}
	return &leo8Rebuild{enc: enc, buf: make([][]byte, enc.n), take: take}, nil
}

// release returns every buffer the call took.
func (work *leo8Rebuild) release() {
	work.enc.workAlloc.Put(work.take)
}

// run rebuilds the lost shards over the bytes [start, stop) of every shard. run multiplies the inputs
// by their factor. The two transforms run with the formal derivative between them, and run multiplies
// the outputs by their factor again.
func (work *leo8Rebuild) run(shards [][]byte, lost []bool, locator leo8Locator, positions []int, start, stop int) {
	n, m, k, p := work.enc.n, work.enc.m, work.enc.dataShards, work.enc.parityShards
	kernels := work.enc.kernels
	length := stop - start
	for i := range work.buf {
		work.buf[i] = work.take[i][:length]
	}
	// The inputs. A position whose shard is missing, the padding past the real parity shards, and the
	// buffers behind the last data position are cleared to zeros. A position that does have a shard
	// enters multiplied by its factor. Where a factor names the multiplier 1, its coefficient is the
	// row of the identity.
	for i := range n {
		switch {
		case i < p && !lost[k+i]:
			leo8MulSet(kernels, work.buf[i], shards[k+i][start:stop], leo8CoefOf(kernels, locator[i]))
		case m <= i && i < m+k && !lost[i-m]:
			leo8MulSet(kernels, work.buf[i], shards[i-m][start:stop], leo8CoefOf(kernels, locator[i]))
		default:
			clear(work.buf[i])
		}
	}
	leo8Inverse(kernels, work.enc.xors, work.buf, nil, n, m+k, -1)
	leoDerivative(work.enc.xors, work.buf, n, length)
	leo8Forward(kernels, work.enc.xors, work.buf, n, m+k, -1)
	for _, i := range positions {
		position := m + i
		if i >= k {
			position = i - k
		}
		leo8MulSet(kernels, shards[i][start:stop], work.buf[position],
			leo8CoefOf(kernels, leo8Cycle-locator[position]))
	}
}
