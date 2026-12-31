// Package reedsolomon is a Reed-Solomon erasure codec for the block layout of MinIO.
//
// The codec builds the same coding matrices and writes the same parity bytes as the Rust crate
// reedsolomon, so two codecs of the same matrices agree on every parity byte. Every matrix, every
// parity shard and every reconstruction the tests check comes from the vector file of the Rust
// crate, testdata of the tests in vectors_test.go.
//
// A block is cut into shards by [Encoder.Split], which lays them out inside one buffer, and
// [Encoder.Encode] fills the parity shards of that layout. [Encoder.Reconstruct] rebuilds shards
// that a reader lost.
//
//	rs, err := reedsolomon.New(8, 4)
//	block := make([]byte, 1<<20, 2*(1<<20))
//	copy(block, object)
//	shards, err := rs.Split(block[:len(object)])
//	err = rs.Encode(shards)
package reedsolomon

import (
	"bytes"
	"io"
	"sync"
)

// maxShards is the largest number of data and parity shards together, which is the number of
// elements of the field the codec multiplies in.
const maxShards = 256

// Encoder encodes and decodes the blocks of one shape. [New] builds it, and one value serves any
// number of goroutines, so a caller that encodes many blocks builds it once per shape and reuses
// it.
//
// Every method that takes a shard list takes the data shards of one block followed by its parity
// shards, all of them the same length. A caller reports a shard it does not have by handing a nil
// slice or an empty one.
//
// These errors have one meaning in every call:
//
//   - [ErrTooFewShards]: a list does not hold exactly the shards of the shape, or fewer shards are
//     present than a rebuild needs.
//   - [ErrShardNoData]: every shard of a list is empty.
//   - [ErrShardSize]: two shards of a list are not of one length.
//   - [ErrInvalidShardSize]: that length is not a multiple of [Extensions.ShardSizeMultiple].
//   - [ErrNotSupported]: the codec is a Leopard codec, which codes only whole blocks. EncodeIdx, Update
//     and DecodeIdx report it.
type Encoder interface {
	// Encode fills the parity shards of shards, which holds the data shards followed by the parity
	// shards. The data shards do not change, so a goroutine may read them while Encode runs.
	Encode(shards [][]byte) error

	// EncodeIdx adds the parity of the data shard dataShard, which the shape has at index idx, into
	// the parity shards of parity. The caller must zero those shards before the first call and must
	// hand every data shard exactly once, which no check here repeats. The data shard does not
	// change. EncodeIdx reports [ErrInvShardNum] when idx names no data shard.
	EncodeIdx(dataShard []byte, idx int, parity [][]byte) error

	// Verify reports whether the parity shards of shards are the parity bytes of its data shards,
	// which is how a reader finds out that a block it read is intact. No shard changes, so a
	// goroutine may read the data shards while Verify runs.
	Verify(shards [][]byte) (bool, error)

	// Reconstruct rebuilds every shard of shards that is missing. A shard is missing where it is a
	// nil slice or an empty one, and a shard that comes back holds the bytes of the block. Where a
	// missing shard already has the capacity for a whole shard, Reconstruct writes the shard into
	// that memory. A caller that reuses its shard buffers for every block therefore pays no
	// allocation for a lost shard. A shard without that capacity gets aligned memory of its own. The
	// shards that are present do not change and their integrity is not checked; call Verify afterwards for
	// that. Reconstruct reports [errSingular] when the present shards cannot produce the missing ones.
	Reconstruct(shards [][]byte) error

	// ReconstructData rebuilds the missing data shards of shards and leaves a missing parity shard
	// empty, which is what a reader that only wants the object needs. The rules for the memory of a
	// rebuilt shard are those of Reconstruct.
	ReconstructData(shards [][]byte) error

	// ReconstructSome rebuilds the missing shards of shards that required names, and leaves every
	// other missing shard empty. required has an entry per shard of the shape, or an entry per data
	// shard, which drops the parity shards. The rules for the memory of a rebuilt shard are those
	// of Reconstruct. A list of any other length is an [ErrInvalidInput]. A Leopard codec reads only the
	// length of required: it rebuilds every missing shard for an entry per shard, and every missing data
	// shard for any other length.
	ReconstructSome(shards [][]byte, required []bool) error

	// Update changes the parity shards of shards for the data shards that changed, which the caller
	// hands in newDatashards. shards holds the data shards as they were and the parity shards as
	// they are; a data shard that did not change may be nil or empty there. A data shard that
	// changed must be as long as a shard of the block in both lists.
	//
	// Update writes the new parity into the parity shards of shards. Update reads the old data shard
	// of every changed shard and consumes that shard. The old shard ends up holding the difference
	// between the old bytes and the new ones, not the block. Update reports [ErrInvalidInput] when the old
	// bytes of a changed shard or a parity shard are missing.
	Update(shards [][]byte, newDatashards [][]byte) error

	// Split cuts data into the data shards of the shape and returns the data shards followed by the
	// parity shards. A shard is the length of data divided by the data shards, rounded up. The last
	// data shard therefore holds the last bytes of the block followed by zeros. Split writes those
	// zeros here. Every parity shard is empty of what the caller wrote, ready for Encode.
	//
	// Where the capacity of data reaches past the block, Split takes the parity shards from that
	// room and copies nothing. Split therefore takes any part of that capacity as its own. A caller that
	// keeps bytes of its own behind the block cuts the capacity first, as data[:len(data):end] does. Split
	// allocates the shards it cannot place in data. Split copies no byte of the block but those of a last
	// shard that does not fit, so the caller must keep data unchanged while it holds the shards.
	//
	// Split lays the shards of a block apart as the rule of [strideGap] asks, which keeps them out of
	// each other's cache sets. Only the parity shards move, which copies nothing, unless
	// [WithSpacedShards] asked for every shard to move, which copies the data shards above the first
	// one onto their start. Split reports [ErrShortData] when data holds no byte.
	Split(data []byte) ([][]byte, error)

	// Join writes the block that the data shards of shards hold to dst, outSize bytes, and is the
	// inverse of Split. Only the data shards are read. Join reports [ErrInvalidInput] for a negative
	// outSize, [ErrReconstructRequired] when a data shard that holds part of those bytes is missing, and
	// [ErrShortData] when the data shards hold fewer bytes. An error of dst is the error of the call.
	Join(dst io.Writer, shards [][]byte, outSize int) error
}

// Extensions is the optional interface every codec of this package implements, next to [Encoder].
// It names the shape of the block and the memory a caller can hand the codec for it.
type Extensions interface {
	// ShardSizeMultiple is the number of bytes a shard length has to be a multiple of, which is 1
	// wherever the codec places no limit.
	ShardSizeMultiple() int

	// DataShards is the number of data shards of the shape.
	DataShards() int

	// ParityShards is the number of parity shards of the shape.
	ParityShards() int

	// TotalShards is the number of data and parity shards together.
	TotalShards() int

	// AllocAligned allocates the shards of one block of the shape. Each shard holds each bytes. Each
	// shard starts on an address that is a multiple of 64 bytes, where the build can align.
	AllocAligned(each int) [][]byte

	// DecodeIdx adds the shards that input holds to the partial decoding in dst. A reader uses
	// DecodeIdx to rebuild shards as the shards of a block arrive, instead of in one call.
	//
	// expectInput names the shards that will be handed in, one entry per shard of the shape. A
	// caller hands every expected shard exactly once, in any order, in one call or in several. dst
	// holds a shard for every shard to rebuild, zeroed before the first call, and nil elsewhere. The
	// number of expected shards has to reach the number of data shards.
	//
	// Where expectInput is nil, DecodeIdx merges instead. input then holds the very slices that dst
	// holds, and DecodeIdx adds each pair together. The merge joins two partial decodings that each
	// carry some of the shards.
	//
	// Every slice a call hands has to be as long as the slices of the calls before it. The caller owns
	// these rules. DecodeIdx reports the ones it can see with an error that joins a text of its own to
	// [ErrInvalidInput], [ErrTooFewShards] or [ErrInvalidShardSize]. It reports [errSingular] where the
	// expected shards do not determine the block.
	DecodeIdx(dst [][]byte, expectInput []bool, input [][]byte) error
}

// reedSolomon is the codec of one shape: a number of data shards, a number of parity shards, and
// the coding matrix of both. It holds no state that a call depends on, so one value serves any
// number of goroutines.
type reedSolomon struct {
	dataShards, parityShards, totalShards int
	// m holds the rows of the coding matrix, the data rows above the parity rows. It is empty for a
	// shape without a parity shard, which needs no matrix at all.
	m matrix
	// parityCoefs holds the parity rows of m laid out flat and row-major as the kernel takes them.
	parityCoefs []byte
	// kern is the kernel that codes its blocks.
	kern kernel
	// xors is the set of generated kernels the binary XOR of a call runs, or nil, which is the sign to
	// add two buffers with the loop of xor_kernel.go. [New] picks the set from the instruction set
	// options of the codec and from the CPU this package runs on.
	xors *xorKernel
	// maxGoroutines is the largest count of goroutines one coding call may use. A count below two
	// leaves the whole of a call to the goroutine that makes it.
	maxGoroutines int
	// spaced is the choice of [WithSpacedShards].
	spaced bool
	// minSplitSize is the smallest byte range one coding call gives a goroutine; see
	// [WithMinSplitSize].
	minSplitSize int
	// roundBytes is the byte count that the range of a coding call is a whole count of, which the
	// kernel of the codec reports; see [kernelSpread].
	roundBytes int
	// codeRound is the bytes one round of a coding covers, which the tuning of the codec left from the
	// caches of the machine and the shape; see [reedSolomon.tune]. A block shorter than it is coded by
	// the calling goroutine where a call only shares its bytes out from a round up.
	codeRound int
	// cache holds the matrices this codec inverted for a rebuild, or nil where the cache is off.
	cache *patternCache[matrix]
	// verifyPool holds the scratch of [reedSolomon.Verify]. One value serves one call.
	verifyPool sync.Pool
}

var _ Extensions = &reedSolomon{}

// Option configures the encoder New builds.
type Option func(*config)

// config holds what the options choose.
type config struct {
	// matrix is which of the named matrices the last matrix option asked for.
	matrix byte
	// fastOneParity asks for the plain binary exclusive-or of the data shards where the shape has one
	// parity shard.
	fastOneParity bool
	// custom holds the parity rows WithCustomMatrix handed, or nil where no such option ran.
	custom [][]byte
	// maxGoroutines is the largest count of goroutines one coding call may use.
	maxGoroutines int
	// shardSize is the bytes one shard of a block is expected to hold. [WithAutoGoroutines] chooses
	// the goroutine count of the coding calls for that size. The field is zero where no option named
	// a size.
	shardSize int
	// spaced is the choice of [WithSpacedShards].
	spaced bool
	// minSplitSize is the smallest byte range one goroutine codes, or 0 where no option asked for a
	// minimum.
	minSplitSize int
	// inversionCache asks that a rebuild keep the matrices it inverted.
	inversionCache bool
	// isaOff names the instruction sets that the instruction set options took away from the codec:
	// [WithSSE2], [WithSSSE3], [WithAVX2], [WithAVX512], [WithGFNI], [WithAVXGFNI], [WithNEON] and
	// [WithSVE]. [New] picks the first dispatch table that needs none of them.
	isaOff isaMask
	// stream holds what the options of [WithStreamBlockSize] and [WithConcurrentStreams] choose for a
	// streaming encoder, which every other call of a codec ignores.
	stream streamSettings
	// leopard is the codec the last Leopard option asked for, or leopardAsNeeded where none did.
	leopard byte
	// workAlloc is the allocator WithWorkAllocator named for the scratch buffers of a Leopard
	// codec, or nil where no option named one and New gives the codec the default allocator.
	workAlloc WorkAllocator
}

// WithSpacedShards lets [reedSolomon.Split] lay every shard of a block apart in the buffer it is
// given. The layout also moves the data shards above the first one, which copies the data shards onto
// their start. The comment of [strideGap] tells which shard sizes get that distance and why.
//
// Every shard after the first one starts one padding distance after the byte its predecessor ends on.
// The layout therefore needs the capacity of the buffer to reach past its last shard. Where the capacity
// does not reach that far, Split lays the data shards where the buffer holds them and pads the parity
// shards apart only, as the default does.
//
// Disabled by default. The default of Split pads the parity shards apart, which copies nothing.
func WithSpacedShards(enabled bool) Option {
	return func(c *config) {
		c.spaced = enabled
	}
}

// New builds the codec of a shape. The default matrix is the Vandermonde matrix of the package,
// scaled so that its top square became the identity; the matrix options of the package choose another
// one. A coding call shares its bytes out over several goroutines, the way [WithMaxGoroutines],
// [WithAutoGoroutines] and [WithMinSplitSize] ask, and a rebuild keeps the matrices it inverted unless
// [WithInversionCache] turns that off. The instruction set options, [WithAVX2] among them, decide the
// dispatch table the codec codes with, so two codecs of one shape can code with different kernels.
//
// Which codec codes the block follows the two shard counts and the two Leopard options. The matrix
// codec codes a shape of 256 shards or fewer that no Leopard option asked for. The matrix codec also
// codes a shape without a parity shard, because such a shape has nothing to code. [WithLeopardGF16]
// asks for the codec of GF(2^16) at any shard count. [WithLeopardGF] asks for a Leopard codec at any
// count, and [WithLeopardGF] chooses the codec of GF(2^8) where the two counts stay within 256 and the
// codec of GF(2^16) above them. A shape above 256 shards is coded by the codec of GF(2^16) whatever the
// options say, because no other codec reaches that far.
//
// New returns [ErrInvShardNum] when dataShards is below one or parityShards is negative. New returns
// [ErrMaxShardNum] when dataShards plus parityShards overflows, or passes what the field of the chosen
// codec holds. A shape whose matrix cannot be inverted reports [errSingular]. A shape whose counts do
// not fit the group rule of a Leopard transform reports [ErrInvShardCombo]. A hand-written parity
// matrix that does not fit the shape reports the error of [WithCustomMatrix].
func New(dataShards, parityShards int, opts ...Option) (Encoder, error) {
	cfg := defaultConfig()
	for _, opt := range opts {
		opt(&cfg)
	}
	if dataShards <= 0 || parityShards < 0 {
		return nil, ErrInvShardNum
	}
	// Every check below, here and in the two Leopard constructors, compares a shard count against the
	// two counts together. total therefore has to be a sum that did not overflow first.
	total := dataShards + parityShards
	if total < dataShards {
		return nil, ErrMaxShardNum
	}
	// The first case takes every shape whose two counts pass maxShards, whatever the options say. That
	// case is what leaves the matrix codec below only shapes its field of eight bits holds. A Leopard
	// constructor repeats the check for its own field, which is wider, and answers the errors of a
	// shape it cannot code.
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
	// Without a parity shard there is nothing to code and nothing to invert. The shape therefore carries no
	// matrix.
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

// KernelName is the name of the kernel that codes the blocks of this encoder.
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
	// One coefficient per parity shard: the column of the coding matrix that belongs to this data
	// shard.
	scratch := gf256ScratchTake(1, rs.parityShards)
	defer scratch.put()
	for p := range scratch.coefs {
		scratch.coefs[p] = rs.parityCoefs[p*rs.dataShards+idx]
	}
	inputs := append(scratch.inputs, dataShard)
	rs.code(scratch.coefs, inputs, parity, len(dataShard), rs.splitIndex(len(dataShard)), false)
	return nil
}

// Verify works through the shards in ranges, so that the parity of one range fits the memory that the
// pool of the codec keeps. A caller that verifies block after block therefore allocates nothing for the
// check after its first call. A range that differs ends the call.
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

// verifyScratch is what one check of [reedSolomon.Verify] borrows from the pool of its codec: the shards
// it computes the parity of a range into, and the list of the data shards cut to that range.
type verifyScratch struct {
	parity, inputs [][]byte
}

// verifyRange is the bytes of every shard that one range of [reedSolomon.Verify] covers: whole pages,
// with a parity of at most 1 MiB and one page per shard. A block of 1 MiB with no more parity
// shards than data shards is one range.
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

// reconstruct rebuilds the missing shards of shards below index last. required, where it is not nil, limits
// the call to the shards it names and holds last entries.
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

	// The lists of the coding come from the pool of the package. The shard lists, the coefficient rows
	// and the index lists are borrowed for this call. A caller that rebuilds the same pattern of lost
	// shards for every block of an object therefore allocates nothing for the coding of a block.
	scratch := gf256ScratchTake(rs.totalShards, toWrite*rs.dataShards)
	defer scratch.put()

	// The first dataShards present shards are the inputs of the coding, and the decoder inverts their rows.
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

	// The rows of the lost shards stand one behind the other in the coefficients of the call, which is the
	// form the kernel reads.
	coefs, outputs := scratch.coefs, scratch.outputs
	for index, shard := range shards[:last] {
		if len(shard) != 0 || required != nil && !required[index] {
			continue
		}
		rs.rebuildRow(coefs[len(outputs)*rs.dataShards:][:rs.dataShards], index, decode)
		// A lost shard that still holds room for a whole shard is rebuilt there. A caller that reuses
		// its shard buffers for every block therefore pays no allocation for a lost shard.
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

// rebuildRow writes into row the coefficients that give the shard of the index from the shards that decode
// was inverted for. The row of a data shard is a row of the inverse. The row of a parity shard is its row
// of the coding matrix, folded into the inverse.
func (rs *reedSolomon) rebuildRow(row []byte, index int, decode matrix) {
	if index < rs.dataShards {
		copy(row, decode[index])
		return
	}
	multiplyRowWithMatrix(row, rs.m[index], decode)
}

// Update codes the parity of the difference between the two versions of the changed shards, and adds it into
// the parity shards. The call turns the old bytes of a changed shard into that difference, range by range.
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
	// Every shard a kernel reads must hold exactly size bytes, because no kernel checks a length again. A
	// data shard without a new version takes no part in the update, so its length does not matter.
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

	// A block whose shard size is a multiple of the page size competes with itself for the cache sets
	// its shards share, so its shards go a padding distance apart.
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

	// A shard size that the cache line does not divide leaves every shard after the first one some bytes
	// off a line start, and a kernel then touches the line at that start twice. The parity shards of such
	// a block go to starts that a line begins at, which copies no byte. The data shards keep the position
	// the buffer gives them, also under WithSpacedShards: moving them copies every data byte, and that
	// copy costs more than the aligned reads gain.
	if rs.parityShards > 0 && linedApart(per, rs.totalShards) {
		head := alignedHead(data, rs.dataShards*per)
		if shards := rs.splitApart(data, per, per, alignUp(per, cacheLine), head); shards != nil {
			return shards, nil
		}
	}

	return cutBuffer(data, rs.totalShards, per), nil
}

// cutBuffer cuts the block that data holds into total shards of per bytes, back to back, as far as the
// capacity of data reaches. The bytes past the block are cleared of whatever the buffer held before.
//
// The shards the buffer cannot hold get memory of their own. The bytes of the block behind the last whole
// shard of the buffer are fewer than one shard holds, so they all go into the first of these shards.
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

// splitApart cuts the block data holds into shards of per bytes inside the capacity of data, or answers nil
// where that capacity does not reach the end of the last shard. The data shards sit dataStride bytes apart,
// and the parity shards sit parStride bytes apart. The first parity shard starts head bytes after the byte
// the last data shard ends on.
//
// Data shard 0 keeps the head of the buffer. Where dataStride is more than per, every data shard above it is
// copied onto its start, the highest one first, so that no shard is written over before its own bytes have
// moved. Every byte of a shard that the block does not fill is cleared of what the buffer held there.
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

// joinShards writes the outSize bytes of the block that the first dataShards shards hold to dst, which is
// the one rule every Join of the package follows but the one of the streams.
//
// The block ends in the first data shard that brings the bytes held so far up to outSize. The shards
// behind that one are never read, so they may be missing. Where the block ends on the byte a shard ends
// on, the shard behind it still gets a write of zero bytes. The error of that write is the error of the
// call.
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

	// Each shard goes to dst whole until the shard in which the block ends, which goes up to the
	// last byte of the block. That shard is the last write.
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

// decodeMatrix returns the inverse of the square matrix whose rows are the coding matrix rows of the
// shards that valid names, which are the shards a reader still has. Where the codec has a rebuild
// cache, the cache returns an inverse it already made for those shards as it is. The caller reads the
// rows it gets and never writes one of them.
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

// code multiplies coefs with inputs into outputs through the kernel, over the first size bytes of each shard, which is
// the one length that the check of the caller found. The goroutines of the call code chunk bytes each.
func (rs *reedSolomon) code(coefs []byte, inputs, outputs [][]byte, size, chunk int, clear bool) {
	call := &codingCall{rs: rs, coefs: coefs, inputs: inputs, outputs: outputs, clear: clear,
		ones: onesCoding(coefs, inputs, clear)}
	call.spread(chunk, size)
}

// codingCall is one coding call of the codec: the coefficients and the shard lists of the whole call,
// and the code that runs each byte range of it.
type codingCall struct {
	rs              *reedSolomon
	coefs           []byte
	inputs, outputs [][]byte
	// changed holds the new bytes of every input of an update, or nothing. The call adds them into the
	// inputs before it codes, which turns the old bytes into the difference.
	changed [][]byte
	clear   bool
	// ones marks a coding of plain copies; see [codeOnes].
	ones bool
}

// run codes the bytes [start, stop) of every shard of the call.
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

// spread shares the size bytes of the call out over goroutines, chunk bytes each. The goroutine that made the
// call codes the last range. Only a call that splits copies itself to the heap, which its goroutines share.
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

// ceilDiv is a divided by b, rounded up.
func ceilDiv(a, b int) int {
	return (a + b - 1) / b
}

// checkShards checks that every shard of a call is as long as the first shard that holds a byte, or
// empty where nilok allows a missing shard. It reports ErrShardNoData when every shard is empty, and
// ErrShardSize where a shard is of another length than the block and empty is no answer.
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

// shardSize is the length of the first shard that holds a byte, or 0 where the list holds nothing at
// all.
func shardSize(shards [][]byte) int {
	for _, shard := range shards {
		if len(shard) != 0 {
			return len(shard)
		}
	}
	return 0
}
