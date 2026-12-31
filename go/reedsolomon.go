// Package reedsolomon is a Reed-Solomon erasure codec. It adds parity shards to the data shards of a block, and
// rebuilds lost shards from the ones that are left.
//
// The package has the API of the module that it replaces, github.com/klauspost/reedsolomon, and writes the same bytes.
//
//	enc, err := reedsolomon.New(8, 4)
//	shards, err := enc.Split(block) // 8 data shards and 4 parity shards of zeros
//	err = enc.Encode(shards)        // fills the parity shards
//
//	shards[2] = nil                 // a lost shard
//	err = enc.Reconstruct(shards)   // gives it back
package reedsolomon

import (
	"bytes"
	"io"
	"sync"
)

// maxShards is the count of elements of GF(2^8). The matrix codec needs one element per shard.
const maxShards = 256

// Encoder codes blocks of one shape, which is a count of data shards and a count of parity shards. [New] builds it. One
// Encoder serves any number of goroutines at the same time.
//
// A shard list holds the data shards of a block and then its parity shards, all of one length. A nil or empty shard is
// a missing one.
//
// These errors mean the same in every method:
//
//   - [ErrTooFewShards]: the list has another length than the shape, or too few shards are present for a rebuild.
//   - [ErrShardNoData]: every shard is empty.
//   - [ErrShardSize]: two shards differ in length.
//   - [ErrInvalidShardSize]: the shard length is not a multiple of [Extensions.ShardSizeMultiple].
//   - [ErrNotSupported]: a Leopard codec got a call of EncodeIdx, Update or DecodeIdx.
type Encoder interface {
	// Encode computes the parity shards and writes them over the last shards of the list. It only reads the data
	// shards.
	Encode(shards [][]byte) error

	// EncodeIdx adds the share of one data shard to the parity shards. idx is the index of that data shard, and any
	// other index is an [ErrInvShardNum]. Without parity shards the call does nothing.
	//
	// The parity is complete after one call per data shard, in any order. The caller zeros the parity shards before the
	// first call. EncodeIdx cannot notice a data shard that comes twice or never.
	EncodeIdx(dataShard []byte, idx int, parity [][]byte) error

	// Verify reports whether the parity shards match the data shards. It changes no shard.
	Verify(shards [][]byte) (bool, error)

	// Reconstruct rebuilds every missing shard. It returns an error when the shards that are left do not determine the
	// missing ones, which can happen with [WithPAR1Matrix] and [WithCustomMatrix].
	//
	// A missing shard with the capacity for a whole shard is rebuilt in that memory, so a caller that passes shard[:0]
	// saves the allocation. Reconstruct does not check the shards that are present. Verify does that afterwards.
	Reconstruct(shards [][]byte) error

	// ReconstructData rebuilds the missing data shards as Reconstruct does, and leaves missing parity shards empty.
	ReconstructData(shards [][]byte) error

	// ReconstructSome rebuilds the missing shards that required marks, as Reconstruct does, and leaves the others
	// empty. required has one entry per shard, or one entry per data shard to leave out the parity. Any other length is
	// an [ErrInvalidInput].
	//
	// A Leopard codec cannot rebuild single shards. It rebuilds every missing shard when required has an entry per
	// shard, and otherwise every missing data shard.
	ReconstructSome(shards [][]byte, required []bool) error

	// Update brings the parity up to date after some data shards changed, without reading the others. shards holds the
	// old data shards and the old parity. newDatashards holds the new version of every changed data shard, and nil for
	// the rest.
	//
	// Update destroys the old version of a changed shard: it leaves the XOR of the old and the new bytes there. An
	// unchanged data shard may be nil in shards. A missing parity shard, or a missing old version, is an
	// [ErrInvalidInput].
	Update(shards [][]byte, newDatashards [][]byte) error

	// Split cuts data into data shards and adds parity shards of zeros. A shard has the length of data divided by the
	// count of data shards, rounded up to a multiple of [Extensions.ShardSizeMultiple]. Zeros fill the last data shard.
	// Empty data is an [ErrShortData].
	//
	// Split copies no data as long as it finds room. The data shards are slices of data, so the caller keeps data
	// unchanged while it uses them. The parity shards come from the capacity behind data. Split may write to all of
	// that capacity, so a caller that keeps other bytes there passes data[:len(data):end]. Shards that do not fit get
	// new memory.
	//
	// The matrix codec lays large shards out for the caches: where the capacity allows it, there is a gap in front of
	// each parity shard. [WithSpacedShards] adds gaps between the data shards too.
	Split(data []byte) ([][]byte, error)

	// Join writes the first outSize bytes of the block to dst. It is the inverse of Split and reads only the data
	// shards.
	//
	// A missing shard that holds some of these bytes is an [ErrReconstructRequired]. Too few bytes in the shards are an
	// [ErrShortData], and a negative outSize is an [ErrInvalidInput]. Join returns an error of dst as it is.
	Join(dst io.Writer, shards [][]byte, outSize int) error
}

// Extensions holds further methods that every Encoder of this package has. A caller reaches them with a type assertion:
//
//	ext := enc.(reedsolomon.Extensions)
type Extensions interface {
	// ShardSizeMultiple is the number that the length of a shard must be a multiple of. It is 1 for the matrix codec
	// and 64 for a Leopard codec.
	ShardSizeMultiple() int

	// DataShards is the count of data shards.
	DataShards() int

	// ParityShards is the count of parity shards.
	ParityShards() int

	// TotalShards is the count of data shards and parity shards together.
	TotalShards() int

	// AllocAligned allocates the shards of one block, each of the given length. Every shard starts on a multiple of 64
	// bytes, where the kernels are fastest.
	AllocAligned(each int) [][]byte

	// DecodeIdx rebuilds shards step by step, while the shards of the block arrive.
	//
	// expectInput has one entry per shard and marks the shards that will arrive, at least as many as there are data
	// shards. dst holds a zeroed shard for every shard to rebuild, and nil for the others. input holds the shards that
	// this call adds, and nil for the others. dst is complete after every marked shard came exactly once, in any order
	// and in any number of calls.
	//
	// With a nil expectInput, DecodeIdx adds the shards of input to those of dst instead. That joins two partial
	// decodings of the same block with the same expectInput, for example from two machines.
	//
	// DecodeIdx returns an error that wraps [ErrInvalidInput], [ErrTooFewShards] or [ErrInvalidShardSize] for lists
	// that do not fit together. It cannot notice a shard that comes twice or never.
	DecodeIdx(dst [][]byte, expectInput []bool, input [][]byte) error
}

// reedSolomon is the matrix codec. A call changes only cache and verifyPool, which are safe for concurrent use.
type reedSolomon struct {
	dataShards, parityShards, totalShards int
	// m is the coding matrix, one row per shard. It is nil without parity shards.
	m matrix
	// parityCoefs holds the parity rows of m end to end, as the kernels read them.
	parityCoefs []byte
	kern        kernel
	// xors is nil where [xorSlices] runs its Go loop.
	xors *xorKernel
	// maxGoroutines, minSplitSize, roundBytes and codeRound come from [reedSolomon.tune].
	maxGoroutines int
	spaced        bool
	// minSplitSize is the least count of bytes per shard that a goroutine codes.
	minSplitSize int
	// roundBytes is the pass of the kernel. A goroutine codes a multiple of it, so that only the last one has a tail.
	roundBytes int
	// codeRound is the count of bytes per shard that fit the cache together. EncodeIdx starts goroutines only for
	// longer shards.
	codeRound int
	// cache holds inverted matrices by the shards they were made from. It is nil when [WithInversionCache] is off.
	cache *patternCache[matrix]
	// verifyPool holds values of type *verifyScratch.
	verifyPool sync.Pool
}

var _ Extensions = &reedSolomon{}

// Option changes how [New] or [NewStream] builds a codec.
type Option func(*config)

// config is what the options of a call write. The zero value of a field means that no option set it, unless
// [defaultConfig] sets it.
type config struct {
	// matrix is one of the constants matrixKind.
	matrix        byte
	fastOneParity bool
	// custom wins over matrix and fastOneParity.
	custom        [][]byte
	maxGoroutines int
	// shardSize comes from [WithAutoGoroutines].
	shardSize      int
	spaced         bool
	minSplitSize   int
	inversionCache bool
	// isaOff holds the instruction sets that the codec must not use.
	isaOff isaMask
	stream streamSettings
	// leopard is one of the constants leopardAsNeeded, leopardGF16 and leopardGF8.
	leopard   byte
	workAlloc WorkAllocator
}

// WithSpacedShards makes [Encoder.Split] put a gap in front of every shard, not only in front of the parity shards. The
// gaps keep shards whose length is a multiple of 4096 bytes from competing for the same cache sets.
//
// Split must then copy the data shards behind the first one, within the capacity of its argument. Without enough
// capacity it falls back to its default layout. The option is off by default.
func WithSpacedShards(enabled bool) Option {
	return func(c *config) {
		c.spaced = enabled
	}
}

// New builds the codec of a shape.
//
//   - Up to 256 shards, it is a matrix codec with a Vandermonde matrix. [WithCauchyMatrix], [WithPAR1Matrix],
//     [WithJerasureMatrix], [WithFastOneParityMatrix] and [WithCustomMatrix] choose another matrix.
//   - Above 256 shards, it is the Leopard codec of GF(2^16). [WithLeopardGF] and [WithLeopardGF16] ask for a Leopard
//     codec at any size.
//
// The codec uses the fastest kernels that the CPU has and that the options allow.
//
// New returns [ErrInvShardNum] without a data shard or with a negative count of parity shards, [ErrMaxShardNum] for
// more shards than the field of the codec holds, and [ErrInvShardCombo] for a pair of counts that a Leopard codec
// cannot code. A custom matrix that is too small is an error too.
func New(dataShards, parityShards int, opts ...Option) (Encoder, error) {
	cfg := defaultConfig()
	for _, opt := range opts {
		opt(&cfg)
	}
	if dataShards <= 0 || parityShards < 0 {
		return nil, ErrInvShardNum
	}
	// The checks below compare total with a limit, so it must not have wrapped around.
	total := dataShards + parityShards
	if total < dataShards {
		return nil, ErrMaxShardNum
	}
	// The first case also takes every shape above maxShards, so the matrix codec below never sees one.
	switch {
	case cfg.leopard == leopardGF16 && parityShards > 0 || total > maxShards:
		return newLeopard(&leo16, dataShards, parityShards, &cfg)
	case cfg.leopard == leopardGF8 && parityShards > 0:
		return newLeopard(&leo8, dataShards, parityShards, &cfg)
	}
	rs := &reedSolomon{
		dataShards:   dataShards,
		parityShards: parityShards,
		totalShards:  total,
		kern:         tableKernel{},
		xors:         xorKernelOf(cfg.isaOff),
		spaced:       cfg.spaced,
	}
	if parityShards > 0 {
		var err error
		rs.m, err = codingMatrix(&cfg, dataShards, total)
		if err != nil {
			return nil, err
		}
		if cfg.inversionCache {
			rs.cache = newPatternCache[matrix](dataShards * dataShards)
		}
		rs.parityCoefs = bytes.Join(rs.m[dataShards:], nil)
		rs.kern = gf256KernelOf(rs.parityCoefs, dataShards, parityShards, cfg.isaOff)
	}
	rs.tune(&cfg)
	return rs, nil
}

// KernelName names the kernel that Encode runs, for logs and benchmarks. It is no method of [Encoder] or [Extensions].
func (rs *reedSolomon) KernelName() string {
	return rs.kern.name()
}

func (rs *reedSolomon) ShardSizeMultiple() int { return 1 }
func (rs *reedSolomon) DataShards() int        { return rs.dataShards }
func (rs *reedSolomon) ParityShards() int      { return rs.parityShards }
func (rs *reedSolomon) TotalShards() int       { return rs.totalShards }

func (rs *reedSolomon) AllocAligned(each int) [][]byte { return AllocAligned(rs.totalShards, each) }

func (rs *reedSolomon) Encode(shards [][]byte) error {
	if len(shards) != rs.totalShards {
		return ErrTooFewShards
	}
	if err := checkShards(shards, false); err != nil {
		return err
	}
	size := len(shards[0])
	rs.code(rs.parityCoefs, shards[:rs.dataShards], shards[rs.dataShards:], size, rs.splitRange(size), true)
	return nil
}

func (rs *reedSolomon) EncodeIdx(dataShard []byte, idx int, parity [][]byte) error {
	if len(parity) != rs.parityShards {
		return ErrTooFewShards
	}
	if len(parity) == 0 {
		return nil
	}
	if idx < 0 || idx >= rs.dataShards {
		return ErrInvShardNum
	}
	if err := checkShards(parity, false); err != nil {
		return err
	}
	if len(parity[0]) != len(dataShard) {
		return ErrShardSize
	}
	// The share of one data shard is its column of the coding matrix.
	scratch := gf256ScratchTake(1, rs.parityShards)
	defer scratch.put()
	for p := range scratch.coefs {
		scratch.coefs[p] = rs.parityCoefs[p*rs.dataShards+idx]
	}
	inputs := append(scratch.inputs, dataShard)
	rs.code(scratch.coefs, inputs, parity, len(dataShard), rs.splitIndex(len(dataShard)), false)
	return nil
}

// Verify codes the parity into pooled memory, one range of the shards after the other. It stops at the first range that
// differs.
func (rs *reedSolomon) Verify(shards [][]byte) (bool, error) {
	if len(shards) != rs.totalShards {
		return false, ErrTooFewShards
	}
	if err := checkShards(shards, false); err != nil {
		return false, err
	}
	inputs, toCheck, size := shards[:rs.dataShards], shards[rs.dataShards:], len(shards[0])
	if len(toCheck) == 0 {
		return true, nil
	}
	each := min(size, verifyRange(len(toCheck)))
	v, _ := rs.verifyPool.Get().(*verifyScratch)
	if v == nil {
		v = &verifyScratch{inputs: make([][]byte, len(inputs))}
	}
	if len(v.parity) == 0 || cap(v.parity[0]) < each {
		v.parity = AllocAligned(len(toCheck), each)
	}
	ok := true
	for start := 0; start < size && ok; start += each {
		n := min(each, size-start)
		cut := inputs
		if n < size {
			cut = v.inputs
			for i, shard := range inputs {
				cut[i] = shard[start : start+n]
			}
		}
		for i := range v.parity {
			v.parity[i] = v.parity[i][:n]
		}
		rs.code(rs.parityCoefs, cut, v.parity, n, rs.splitRange(n), true)
		for i, computed := range v.parity {
			ok = ok && bytes.Equal(computed, toCheck[i][start:start+n])
		}
	}
	clear(v.inputs)
	rs.verifyPool.Put(v)
	return ok, nil
}

// verifyScratch holds the computed parity of one range, and the data shards cut to that range.
type verifyScratch struct {
	parity, inputs [][]byte
}

// verifyRange is the length of a range in whole pages. It bounds the computed parity to about 1 MiB. A MinIO block of 1
// MiB fits in one range, because it has no more parity shards than data shards.
func verifyRange(parityShards int) int {
	return alignUp((1<<20)/parityShards, pageSize)
}

func (rs *reedSolomon) Reconstruct(shards [][]byte) error {
	return rs.reconstruct(shards, rs.totalShards, nil)
}

func (rs *reedSolomon) ReconstructData(shards [][]byte) error {
	return rs.reconstruct(shards, rs.dataShards, nil)
}

func (rs *reedSolomon) ReconstructSome(shards [][]byte, required []bool) error {
	if len(required) != rs.dataShards && len(required) != rs.totalShards {
		return ErrInvalidInput
	}
	return rs.reconstruct(shards, len(required), required)
}

// reconstruct rebuilds the missing shards below the index last. A required that is not nil limits it to the shards that
// are marked there.
func (rs *reedSolomon) reconstruct(shards [][]byte, last int, required []bool) error {
	if len(shards) != rs.totalShards {
		return ErrTooFewShards
	}
	if err := checkShards(shards, true); err != nil {
		return err
	}
	size := shardSize(shards)
	present, toWrite := 0, 0
	for index, shard := range shards {
		switch {
		case len(shard) != 0:
			present++
		case index < last && (required == nil || required[index]):
			toWrite++
		}
	}
	if toWrite == 0 {
		return nil
	}
	if present < rs.dataShards {
		return ErrTooFewShards
	}

	scratch := gf256ScratchTake(rs.totalShards, toWrite*rs.dataShards)
	defer scratch.put()

	// Any dataShards shards determine the block. The first ones that are present serve.
	valid, inputs := scratch.valid, scratch.inputs
	for index, shard := range shards {
		if len(shard) != 0 && len(valid) < rs.dataShards {
			valid = append(valid, index)
			inputs = append(inputs, shard)
		}
	}
	decode, err := rs.decodeMatrix(valid)
	if err != nil {
		return err
	}

	coefs, outputs := scratch.coefs, scratch.outputs
	for index, shard := range shards[:last] {
		if len(shard) != 0 || required != nil && !required[index] {
			continue
		}
		rs.rebuildRow(coefs[len(outputs)*rs.dataShards:][:rs.dataShards], index, decode)
		if cap(shard) >= size {
			shard = shard[:size]
		} else {
			shard = AllocAligned(1, size)[0]
		}
		shards[index] = shard
		outputs = append(outputs, shard)
	}
	rs.code(coefs, inputs, outputs, size, rs.splitRange(size), true)
	return nil
}

// rebuildRow writes the coefficients that compute one shard from the shards behind decode. decode gives the data
// shards. A parity shard is its row of the coding matrix times those.
func (rs *reedSolomon) rebuildRow(row []byte, index int, decode matrix) {
	if index < rs.dataShards {
		copy(row, decode[index])
		return
	}
	multiplyRowWithMatrix(row, rs.m[index], decode)
}

// Update adds the difference between the old and the new version of each changed shard, coded with the parity rows. The
// old version is the memory for that difference.
func (rs *reedSolomon) Update(shards [][]byte, newDatashards [][]byte) error {
	if len(shards) != rs.totalShards || len(newDatashards) != rs.dataShards {
		return ErrTooFewShards
	}
	if err := checkShards(shards, true); err != nil {
		return err
	}
	if err := checkShards(newDatashards, true); err != nil {
		return err
	}
	// The kernels check no length, so every shard that they touch must have this one.
	size := shardSize(shards)
	for i, changed := range newDatashards {
		switch {
		case len(changed) == 0:
		case len(changed) != size:
			return ErrShardSize
		case len(shards[i]) != size:
			return ErrInvalidInput
		}
	}
	outputs := shards[rs.dataShards:]
	for _, shard := range outputs {
		if len(shard) != size {
			return ErrInvalidInput
		}
	}
	if len(outputs) == 0 {
		return nil
	}
	scratch := gf256ScratchTake(rs.dataShards, len(rs.parityCoefs))
	defer scratch.put()
	inputs, changed, coefs := scratch.inputs, scratch.outputs, scratch.coefs[:0]
	for i, shard := range newDatashards {
		if len(shard) != 0 {
			inputs = append(inputs, shards[i])
			changed = append(changed, shard)
		}
	}
	for _, row := range rs.m[rs.dataShards:] {
		for i, shard := range newDatashards {
			if len(shard) != 0 {
				coefs = append(coefs, row[i])
			}
		}
	}
	call := &codingCall{rs: rs, coefs: coefs, inputs: inputs, outputs: outputs, changed: changed}
	call.spread(rs.splitUpdate(size), size)
	return nil
}

func (rs *reedSolomon) Split(data []byte) ([][]byte, error) {
	if len(data) == 0 {
		return nil, ErrShortData
	}
	if rs.totalShards == 1 {
		return [][]byte{data}, nil
	}

	per := ceilDiv(len(data), rs.dataShards)
	if gap := strideGap(per, rs.totalShards); gap != 0 {
		if rs.spaced {
			if shards := rs.splitApart(data, per, per+gap, per+gap, gap); shards != nil {
				return shards, nil
			}
		}
		if shards := rs.splitApart(data, per, per, per+gap, gap); shards != nil {
			return shards, nil
		}
	}

	// A shard that starts inside a cache line makes a kernel touch that line twice. Moving the empty parity shards to
	// line starts is free. Moving the data shards would copy them, which costs more than it gains.
	if rs.parityShards > 0 && linedApart(per, rs.totalShards) {
		head := alignedHead(data, rs.dataShards*per)
		if shards := rs.splitApart(data, per, per, alignUp(per, cacheLine), head); shards != nil {
			return shards, nil
		}
	}

	return cutBuffer(data, rs.totalShards, per), nil
}

// cutBuffer cuts data into total shards of per bytes without a gap. It clears the bytes behind the block.
//
// The shards that do not fit the capacity of data get new memory. Fewer than per bytes of the block can lie behind the
// last shard that fits, so they all go into the first new shard.
func cutBuffer(data []byte, total, per int) [][]byte {
	room := data[:min(cap(data), total*per)]
	clear(room[len(data):])
	shards := make([][]byte, total)
	inRoom := len(room) / per
	for i := range inRoom {
		shards[i] = room[i*per : (i+1)*per : (i+1)*per]
	}
	if inRoom < total {
		own := AllocAligned(total-inRoom, per)
		if behind := inRoom * per; behind < len(data) {
			copy(own[0], room[behind:])
		}
		copy(shards[inRoom:], own)
	}
	return shards
}

// splitApart cuts data into shards of per bytes with gaps, or returns nil when the capacity of data is too small. A
// data shard starts dataStride bytes behind the one before it, and a parity shard parStride bytes. The first parity
// shard starts head bytes behind the end of the data shards.
//
// With a dataStride above per, the data shards move up. The last one moves first, so that none is overwritten before it
// moved. Bytes that the block does not fill are cleared.
func (rs *reedSolomon) splitApart(data []byte, per, dataStride, parStride, head int) [][]byte {
	lastData := (rs.dataShards-1)*dataStride + per
	end := lastData + head + (rs.parityShards-1)*parStride + per
	if end > cap(data) {
		return nil
	}
	buf := data[:end]
	if dataStride > per {
		for i := rs.dataShards - 1; i > 0; i-- {
			copy(buf[i*dataStride:][:per], data[i*per:min((i+1)*per, len(data))])
		}
	}

	shards := make([][]byte, rs.totalShards)
	for i := range rs.dataShards {
		start := i * dataStride
		shards[i] = buf[start : start+per : start+per]
	}
	tail := lastData - per + max(len(data)-(rs.dataShards-1)*per, 0)
	clear(buf[tail:lastData])
	for i := range rs.parityShards {
		start := lastData + head + i*parStride
		shard := buf[start : start+per : start+per]
		clear(shard)
		shards[rs.dataShards+i] = shard
	}
	return shards
}

func (rs *reedSolomon) Join(dst io.Writer, shards [][]byte, outSize int) error {
	return joinShards(dst, shards, rs.dataShards, outSize)
}

// joinShards implements Join for both codecs. It never looks at the shards behind the end of the block, so those may be
// missing.
//
// Where the block ends with a shard, the next shard still gets a write of zero bytes, as in upstream. An error of that
// write is the error of the call.
func joinShards(dst io.Writer, shards [][]byte, dataShards, outSize int) error {
	if outSize < 0 {
		return ErrInvalidInput
	}
	if len(shards) < dataShards {
		return ErrTooFewShards
	}
	data := shards[:dataShards]
	held, lost := 0, false
	for _, shard := range data {
		if shard == nil {
			return ErrReconstructRequired
		}
		lost = lost || len(shard) == 0
		if held += len(shard); held >= outSize {
			break
		}
	}
	if held < outSize {
		return ErrShortData
	}
	if lost && outSize > 0 {
		return ErrReconstructRequired
	}

	left := outSize
	for _, shard := range data {
		take := min(left, len(shard))
		n, err := dst.Write(shard[:take])
		if err != nil || take < len(shard) {
			return err
		}
		left -= n
	}
	return nil
}

// decodeMatrix returns the matrix that computes the data shards from the shards that valid names. The cache shares it
// between calls, so the caller must not change it.
func (rs *reedSolomon) decodeMatrix(valid []int) (matrix, error) {
	var key shardPattern
	for _, index := range valid {
		key.add(index)
	}
	return rs.cache.get(key, func() (matrix, error) {
		rows := make(matrix, rs.dataShards)
		for r, index := range valid {
			rows[r] = rs.m[index]
		}
		return invert(rows)
	})
}

// code multiplies the matrix coefs with inputs into the first size bytes of outputs. chunk is the count of bytes per
// goroutine. With clear it overwrites the outputs, and without clear it adds to them.
func (rs *reedSolomon) code(coefs []byte, inputs, outputs [][]byte, size, chunk int, clear bool) {
	call := &codingCall{rs: rs, coefs: coefs, inputs: inputs, outputs: outputs, clear: clear,
		ones: onesCoding(coefs, inputs, clear)}
	call.spread(chunk, size)
}

// codingCall is one multiply and the work that each of its goroutines does.
type codingCall struct {
	rs              *reedSolomon
	coefs           []byte
	inputs, outputs [][]byte
	// changed is set by Update alone: the new versions of the inputs, which hold the old ones.
	changed [][]byte
	clear   bool
	ones    bool
}

func (c *codingCall) run(start, stop int) {
	for i, shard := range c.changed {
		xorSlices(c.rs.xors, c.inputs[i][start:stop], shard[start:stop])
	}
	if c.ones {
		codeOnes(c.inputs[0], c.outputs, start, stop)
		return
	}
	c.rs.kern.code(c.coefs, c.inputs, c.outputs, start, stop, c.clear)
}

// spread runs the call in ranges of chunk bytes, one goroutine each. The calling goroutine takes the last range. The
// copy to the heap is there only for a call that splits, so that a small call allocates nothing.
func (c *codingCall) spread(chunk, size int) {
	if chunk >= size {
		c.run(0, size)
		return
	}
	var wg sync.WaitGroup
	shared := *c
	last := (size - 1) / chunk * chunk
	for start := 0; start < last; start += chunk {
		wg.Go(func() { shared.run(start, start+chunk) })
	}
	shared.run(last, size)
	wg.Wait()
}

func ceilDiv(a, b int) int {
	return (a + b - 1) / b
}

// checkShards returns an error unless all shards have one length above zero. nilok allows empty shards among them.
func checkShards(shards [][]byte, nilok bool) error {
	size := shardSize(shards)
	if size == 0 {
		return ErrShardNoData
	}
	for _, shard := range shards {
		if len(shard) != size && (len(shard) != 0 || !nilok) {
			return ErrShardSize
		}
	}
	return nil
}

// shardSize is the length of the first shard that is not empty, or 0.
func shardSize(shards [][]byte) int {
	for _, shard := range shards {
		if len(shard) != 0 {
			return len(shard)
		}
	}
	return 0
}
