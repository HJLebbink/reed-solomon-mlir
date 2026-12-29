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

// The limits and the sizes the codec works with.
const (
	// maxShards is the largest number of data and parity shards together, which is the number of
	// elements of the field the codec multiplies in.
	maxShards = 256
)

// Encoder encodes and decodes the blocks of one shape. [New] builds it, and one value serves any
// number of goroutines, so a caller that encodes many blocks builds it once per shape and reuses
// it.
//
// Every method that takes a shard list takes the data shards of one block followed by its parity
// shards, all of them the same length. A caller reports a shard it does not have by handing a nil
// slice or an empty one.
type Encoder interface {
	// Encode fills the parity shards of shards, which holds the data shards followed by the parity
	// shards. The data shards do not change, so a goroutine may read them while Encode runs.
	Encode(shards [][]byte) error

	// EncodeIdx adds the parity of the data shard dataShard, which the shape has at index idx, into
	// the parity shards of parity. The caller must zero those shards before the first call and must
	// hand every data shard exactly once, which no check here repeats. The data shard does not
	// change.
	EncodeIdx(dataShard []byte, idx int, parity [][]byte) error

	// Verify reports whether the parity shards of shards are the parity bytes of its data shards,
	// which is how a reader finds out that a block it read is intact. No shard changes, so a
	// goroutine may read the data shards while Verify runs.
	Verify(shards [][]byte) (bool, error)

	// Reconstruct rebuilds every shard of shards that is missing. A shard is missing where it is a
	// nil slice or an empty one, and a shard that comes back holds the bytes of the block. Where a
	// missing shard already has the capacity for a whole shard, Reconstruct writes the shard into
	// that memory. A caller that reuses its shard buffers for every block therefore pays no
	// allocation for a lost shard. The shards that are present do not change and their integrity is
	// not checked; call Verify afterwards for that.
	Reconstruct(shards [][]byte) error

	// ReconstructData rebuilds the missing data shards of shards and leaves a missing parity shard
	// empty, which is what a reader that only wants the object needs. The rules for the memory of a
	// rebuilt shard are those of Reconstruct.
	ReconstructData(shards [][]byte) error

	// ReconstructSome rebuilds the missing shards of shards that required names, and leaves every
	// other missing shard empty. required has an entry per shard of the shape, or an entry per data
	// shard, which drops the parity shards. The rules for the memory of a rebuilt shard are those
	// of Reconstruct. A Leopard codec reads only the length of required: it rebuilds every missing
	// shard for an entry per shard, and every missing data shard for any other length.
	ReconstructSome(shards [][]byte, required []bool) error

	// Update changes the parity shards of shards for the data shards that changed, which the caller
	// hands in newDatashards. shards holds the data shards as they were and the parity shards as
	// they are; a data shard that did not change may be nil or empty there. A data shard that
	// changed must be as long as a shard of the block in both lists.
	//
	// Update writes the new parity into shards[rs.ParityShards():]. Update reads the old data shard
	// of every changed shard and consumes that shard. The old shard ends up holding the difference
	// between the old bytes and the new ones, not the block.
	Update(shards [][]byte, newDatashards [][]byte) error

	// Split cuts data into the data shards of the shape and returns the data shards followed by the
	// parity shards. A shard is the length of data divided by the data shards, rounded up. The last
	// data shard therefore holds the last bytes of the block followed by zeros. Split writes those
	// zeros here. Every parity shard is empty of what the caller wrote, ready for Encode.
	//
	// Where the capacity of data reaches past the block, Split takes the parity shards from that
	// room and copies nothing. The layout serves a caller that encodes one reused buffer at a time.
	// Split needs that room in the capacity of data. Otherwise Split allocates the shards it
	// cannot place in data. Split copies no byte of the block, so the caller must keep data
	// unchanged while it holds the shards.
	//
	// Split lays the shards of a block apart as the rule of [strideGap] asks, which keeps them out of
	// each other's cache sets. Only the parity shards move, which copies nothing, unless
	// [WithSpacedShards] asked for every shard to move, which copies the data shards above the first
	// one onto their start.
	Split(data []byte) ([][]byte, error)

	// Join writes the block that the data shards of shards hold to dst, outSize bytes, and is the
	// inverse of Split. Only the data shards are read.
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
	// caller hands every expected shard exactly once, in any order, each in its own call. dst holds
	// nil where a shard is to be rebuilt and the bytes a reader already has elsewhere. The number
	// of expected shards has to reach the number of data shards.
	//
	// Where expectInput is nil, DecodeIdx merges instead. input then holds the very slices that dst
	// holds, and DecodeIdx adds each pair together. The merge joins two partial decodings that each
	// carry some of the shards.
	//
	// Every slice a call hands has to be as long as the slices of the calls before it. A shard that
	// is to be rebuilt has to be zeroed before the first call. The caller owns these rules;
	// DecodeIdx reports the ones it can see with [ErrInvalidInput] and [ErrInvalidShardSize].
	DecodeIdx(dst [][]byte, expectInput []bool, input [][]byte) error
}

// reedSolomon is the codec of one shape: a number of data shards, a number of parity shards, and
// the coding matrix of both. It holds no state that a call depends on, so one value serves any
// number of goroutines.
type reedSolomon struct {
	// dataShards is the number of data shards of the shape.
	dataShards int
	// parityShards is the number of parity shards of the shape.
	parityShards int
	// totalShards is the number of data and parity shards together.
	totalShards int
	// m holds the rows of the coding matrix, the data rows above the parity rows. It is empty for a
	// shape without a parity shard, which needs no matrix at all.
	m matrix
	// parity holds the rows that produce the parity shards, which are the rows of m below the
	// identity.
	parity [][]byte
	// parityCoefs holds the same rows laid out flat and row-major as the kernel takes them.
	parityCoefs []byte
	// kern is the kernel that codes its blocks.
	kern kernel
	// xors is the set of generated kernels the binary XOR of a call runs, or nil, which is the sign to
	// add two buffers with the loop of xor_kernel.go. [New] picks the set from the instruction set
	// options of the codec and from the CPU this package runs on.
	xors *xorKernelSet
	// maxGoroutines is the largest count of goroutines one coding call may use. A count below two
	// leaves the whole of a call to the goroutine that makes it.
	maxGoroutines int
	// spacing is the distance Split puts between the shards of one block inside the buffer it is
	// given.
	spacing shardSpacing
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
	cache *rebuildCache
	// verifyPool holds the memory the parity check of this codec borrows for one call: the shards that
	// hold the parity [reedSolomon.Verify] computes. One value serves one call, so a caller that verifies
	// block after block of one reused size finds the same memory back and allocates nothing for the check.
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
	// spacing chooses how far Split lays the shards of one block apart. The zero value is
	// spaceParity, the layout of a codec built without options.
	spacing shardSpacing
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

// shardSpacing is the distance Split puts between the shards of one block inside the buffer it is
// given. The distance itself follows the rule of [strideGap]; the spacing decides which shards of the
// block it moves apart.
type shardSpacing int

const (
	// spaceParity lays the parity shards apart from the data shards and from each other, which copies
	// nothing. It is the layout of a codec built without options.
	spaceParity shardSpacing = iota
	// spaceAll lays every shard apart, which copies the data shards above the first one onto their
	// start. [WithSpacedShards] chooses it.
	spaceAll
	// spaceBack keeps every shard back to back, where the buffer holds them. Only the tests of this
	// package ask for it, so that one test binary times all three layouts beside each other.
	spaceBack
)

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
		if enabled {
			c.spacing = spaceAll
			return
		}
		c.spacing = spaceParity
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
	if cfg.workAlloc == nil {
		cfg.workAlloc = new(defaultWorkAllocator)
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
		return newFF16(dataShards, parityShards, cfg.workAlloc, cfg.isaOff)
	case cfg.leopard == leopardGF8 && parityShards > 0:
		enc, err := newLeopardFF8(dataShards, parityShards, cfg.workAlloc, cfg.isaOff)
		if err != nil {
			return nil, err
		}
		if !cfg.inversionCache {
			enc.locators = nil
		}
		return enc, nil
	}
	rs := &reedSolomon{
		dataShards:   dataShards,
		parityShards: parityShards,
		totalShards:  total,
		kern:         tableKernel{},
		xors:         xorKernelOf(cfg.isaOff),
		spacing:      cfg.spacing,
	}
	if parityShards == 0 {
		// Without a parity shard there is nothing to code and nothing to invert. The shape therefore
		// carries no matrix. The portable kernel of the codec codes the empty list of outputs of
		// every call.
		rs.tune(&cfg)
		return rs, nil
	}
	var err error
	rs.m, err = codingMatrix(&cfg, dataShards, total)
	if err != nil {
		return nil, err
	}
	if cfg.inversionCache {
		rs.cache = newRebuildCache()
	}
	// The parity rows are the rows of the coding matrix below the identity. The list of the parity
	// rows is therefore a slice of the list of rows, not a copy of the list.
	rs.parity = rs.m[dataShards:]
	rs.parityCoefs = flatRows(rs.parity)
	rs.kern = gf256KernelOf(rs.m[dataShards:], rs.parityCoefs, dataShards, parityShards, cfg.isaOff)
	rs.tune(&cfg)
	return rs, nil
}

// KernelName is the name of the kernel that codes the blocks of this encoder.
func (rs *reedSolomon) KernelName() string {
	return rs.kern.name()
}

// ShardSizeMultiple is the number of bytes a shard length has to be a multiple of.
func (rs *reedSolomon) ShardSizeMultiple() int {
	return 1
}

// DataShards is the number of data shards of the shape.
func (rs *reedSolomon) DataShards() int {
	return rs.dataShards
}

// ParityShards is the number of parity shards of the shape.
func (rs *reedSolomon) ParityShards() int {
	return rs.parityShards
}

// TotalShards is the number of data and parity shards together.
func (rs *reedSolomon) TotalShards() int {
	return rs.totalShards
}

// AllocAligned allocates the shards of one block of the shape, every shard holding each bytes, with
// the layout of the package function [AllocAligned].
func (rs *reedSolomon) AllocAligned(each int) [][]byte {
	return AllocAligned(rs.totalShards, each)
}

// Encode fills the parity shards of shards, which holds the data shards followed by the parity
// shards, all of one block and all the same length. The data shards do not change.
//
// Encode reports [ErrTooFewShards] when shards does not hold exactly the shards of the shape. Encode
// reports [ErrShardNoData] when every shard is empty, and [ErrShardSize] when the shards are not all
// the same length.
func (rs *reedSolomon) Encode(shards [][]byte) error {
	if len(shards) != rs.totalShards {
		return ErrTooFewShards
	}
	if err := checkShards(shards, false); err != nil {
		return err
	}
	rs.code(rs.parityCoefs, shards[:rs.dataShards], shards[rs.dataShards:], len(shards[0]), true)
	return nil
}

// EncodeIdx adds the parity of the data shard dataShard, which the shape has at index idx, into the
// parity shards of parity, which the caller zeroed before the first call.
//
// EncodeIdx reports [ErrTooFewShards] when parity does not hold exactly the parity shards of the
// shape. EncodeIdx reports [ErrInvShardNum] when idx names no data shard, and [ErrShardNoData] when
// every parity shard is empty. EncodeIdx reports [ErrShardSize] when a parity shard is empty or is of
// another length than the first parity shard. EncodeIdx reports [ErrShardSize] when a parity shard is
// of another length than dataShard.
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
	coefs := scratch.coefs
	for p := range rs.parity {
		coefs[p] = rs.parity[p][idx]
	}
	inputs := scratch.inputs
	inputs[0] = dataShard
	rs.codeMatrix(coefs, inputs, parity, len(dataShard), false, rs.splitIndex)
	return nil
}

// Verify reports whether the parity shards of shards are the parity bytes of its data shards, which
// is how a reader finds out that a block it read is intact. It reports the same errors as Encode.
func (rs *reedSolomon) Verify(shards [][]byte) (bool, error) {
	if len(shards) != rs.totalShards {
		return false, ErrTooFewShards
	}
	if err := checkShards(shards, false); err != nil {
		return false, err
	}
	return rs.checkSomeShards(rs.parityCoefs, shards[:rs.dataShards], shards[rs.dataShards:], len(shards[0])), nil
}

// checkSomeShards codes the parity of the data shards inputs into memory of its own and compares every
// shard of toCheck with what it wrote, which answers the question of Verify. The byte count is the one
// length that the check of the caller found. The output shards come from the pool of the codec. A
// caller that verifies block after block of one reused size therefore allocates nothing for this check
// after its first call.
func (rs *reedSolomon) checkSomeShards(coefs []byte, inputs, toCheck [][]byte, size int) bool {
	if len(toCheck) == 0 {
		return true
	}
	taken := rs.verifyPool.Get()
	if taken == nil {
		taken = new(verifyScratch)
	}
	scratch := taken.(*verifyScratch)
	outputs := scratch.outputs(len(toCheck), size)
	rs.code(coefs, inputs, outputs, size, true)
	ok := true
	for o, calculated := range outputs {
		if !bytes.Equal(calculated, toCheck[o]) {
			ok = false
			break
		}
	}
	if scratch.keeps() {
		rs.verifyPool.Put(scratch)
	}
	return ok
}

// verifyScratch is the memory one parity check borrows from the pool of its codec: the shards that hold
// the parity the check computes. The shards are cut from the buffer that [AllocAligned] built for the
// widest check the codec has made so far. The shards of a check of a reused size are therefore the
// shards of the check before it, and no memory changes hands.
type verifyScratch struct {
	// shards are the output shards of the check, as [AllocAligned] cut them.
	shards [][]byte
	// each is the byte count every entry of shards was allocated room for.
	each int
}

// outputs returns a list of n shards of size bytes each. Where the buffer of v already reaches that
// far, outputs returns the shards of v. Otherwise outputs takes a buffer of [AllocAligned] of its own.
// A reused shard keeps the address it was cut at, so a shard sliced to a shorter length starts where
// the buffer started it.
func (v *verifyScratch) outputs(n, size int) [][]byte {
	if v.each >= size && cap(v.shards) >= n {
		shards := v.shards[:n]
		for i := range shards {
			shards[i] = shards[i][:size]
		}
		return shards
	}
	v.shards = AllocAligned(n, size)
	v.each = size
	return v.shards
}

// verifyScratchMaxBytes is the most parity bytes the pool of one codec may hold for a check of its own.
// It admits the parity of a block of 1 MiB in every shape with no more parity shards than data shards.
// Split rounds each shard up by less than one byte per data shard, so that parity holds at most one byte
// more than 1 MiB per parity shard. A check of a range far bigger than a block hands its buffer back to
// the garbage collector instead of pinning it.
const verifyScratchMaxBytes = 1<<20 + maxShards

// keeps says whether the buffer of v is small enough for the pool of a codec to hold it.
func (v *verifyScratch) keeps() bool {
	return v.each*len(v.shards) <= verifyScratchMaxBytes
}

// Reconstruct rebuilds every shard of shards that is missing, which is a nil or an empty slice. A
// rebuilt shard is filled with the bytes of the block, so it comes back with the shard size.
//
// A missing shard whose capacity already reaches the shard length is sliced to that length and
// rebuilt in that memory. A caller that reuses its shard buffers for every block therefore pays no
// allocation for a lost shard. A nil shard, or one with a smaller capacity, gets aligned memory of
// its own.
//
// The shards that are present are not changed, and their integrity is not checked. Call Verify
// afterwards for that.
//
// Reconstruct reports ErrTooFewShards when shards does not hold exactly the shards of the shape, or
// when fewer shards are present than there are data shards. Reconstruct reports ErrShardNoData when
// every shard is empty. Reconstruct reports ErrShardSize when the present shards are not all the same
// length. Reconstruct reports errSingular when the present shards cannot produce the missing ones.
func (rs *reedSolomon) Reconstruct(shards [][]byte) error {
	return rs.reconstruct(shards, false, nil)
}

// ReconstructData rebuilds the missing data shards of shards and leaves the missing parity shards
// empty, which is what a reader that only wants the object needs. A present data shard is not
// changed, and a missing one is filled, in the memory of that shard where the capacity of the shard
// already reaches the shard length.
//
// It reports the same errors as Reconstruct.
func (rs *reedSolomon) ReconstructData(shards [][]byte) error {
	return rs.reconstruct(shards, true, nil)
}

// ReconstructSome rebuilds the missing shards of shards that required names, and leaves every other
// missing shard as the caller handed it. required has an entry per shard of the shape, or an entry
// per data shard, where a reconstruction of the parity shards is dropped.
//
// It reports the same errors as Reconstruct, and ErrInvalidInput when required has another length
// than the data shards and than the shards of the shape.
func (rs *reedSolomon) ReconstructSome(shards [][]byte, required []bool) error {
	if len(required) != rs.dataShards && len(required) != rs.totalShards {
		return ErrInvalidInput
	}
	return rs.reconstruct(shards, len(required) == rs.dataShards, required)
}

// reconstruct rebuilds the missing shards of shards. dataOnly drops the parity shards, and required,
// where it is not nil, limits the reconstruction to the shards it names.
func (rs *reedSolomon) reconstruct(shards [][]byte, dataOnly bool, required []bool) error {
	if len(shards) != rs.totalShards || required != nil && len(required) < rs.dataShards {
		return ErrTooFewShards
	}
	if err := checkShards(shards, true); err != nil {
		return err
	}
	size := shardSize(shards)

	// A call has nothing to do where nothing is missing. The same holds where the call only wanted the
	// data of the block and every data shard is there. The same holds where the call named no missing
	// shard as required.
	numberPresent, dataPresent, missingRequired := 0, 0, 0
	for index, shard := range shards {
		if len(shard) == 0 {
			if required != nil && index < len(required) && required[index] {
				missingRequired++
			}
			continue
		}
		numberPresent++
		if index < rs.dataShards {
			dataPresent++
		}
	}
	if numberPresent == rs.totalShards || (dataOnly && dataPresent == rs.dataShards) ||
		(required != nil && missingRequired == 0) {
		return nil
	}
	if numberPresent < rs.dataShards {
		return ErrTooFewShards
	}

	// The shards this call writes are the missing shards whose index the call asked for. Where the
	// call wants the whole block back, that set also holds the parity shards.
	wanted := func(index int) bool {
		return required == nil || index < len(required) && required[index]
	}
	toWrite := 0
	for index := 0; index < rs.totalShards; index++ {
		if len(shards[index]) == 0 && wanted(index) && (!dataOnly || index < rs.dataShards) {
			toWrite++
		}
	}

	// The lists of the coding come from the pool of the package. The shard lists, the coefficient rows
	// and the index lists are borrowed for this call. A caller that rebuilds the same pattern of lost
	// shards for every block of an object therefore allocates nothing for the coding of a block.
	scratch := gf256ScratchTake(rs.totalShards, toWrite*rs.dataShards)
	defer scratch.put()

	// The first dataShards present shards are the rows the decoder inverts. The same shards are the
	// inputs that every missing shard is coded from. The shards below them that hold nothing are the
	// rows the inversion is missing. The lists stop at the shard that carries the last row the decoder
	// needs.
	valid := scratch.valid[:rs.dataShards]
	filled := 0
	for index := 0; index < rs.totalShards && filled < rs.dataShards; index++ {
		if len(shards[index]) == 0 {
			continue
		}
		valid[filled] = index
		filled++
	}
	decode, err := rs.decodeMatrix(valid)
	if err != nil {
		return err
	}
	inputs := scratch.inputs[:rs.dataShards]
	for i, index := range valid {
		inputs[i] = shards[index]
	}

	// Every row the coding writes comes from the inverted data matrix. A data shard takes that row. A
	// parity shard takes the row folded into the parity row of the shard. The rows stand one behind
	// the other in the coefficients of the call, which is the form the kernel reads.
	coefs := scratch.coefs
	outputs := scratch.outputs[:toWrite]
	written := 0
	keep := func(index int) []byte {
		shard := shards[index]
		// A missing shard that still holds room for a whole shard is sliced to that length and
		// rebuilt there. A caller that reuses its shard buffers for every block therefore pays no
		// allocation for a lost shard. A nil shard, which holds no room, and one with less room than
		// the shard length get aligned memory of their own.
		if cap(shard) >= size {
			shard = shard[:size]
		} else {
			shard = AllocAligned(1, size)[0]
		}
		shards[index] = shard
		outputs[written] = shard
		row := coefs[written*rs.dataShards : (written+1)*rs.dataShards]
		written++
		return row
	}
	for index := 0; index < rs.dataShards; index++ {
		if len(shards[index]) == 0 && wanted(index) {
			copy(keep(index), decode[index])
		}
	}
	if !dataOnly {
		for index := rs.dataShards; index < rs.totalShards; index++ {
			if len(shards[index]) == 0 && wanted(index) {
				multiplyRowWithMatrix(keep(index), rs.parity[index-rs.dataShards], decode)
			}
		}
	}
	if written == 0 {
		return nil
	}
	rs.codeMatrix(coefs, inputs, outputs[:written], size, true, rs.splitRange)
	return nil
}

// Update changes the parity shards of shards for the data shards that changed.
//
// Update reports ErrTooFewShards when shards does not hold exactly the shards of the shape, or when
// newDatashards does not hold exactly the data shards. Update reports ErrShardNoData when one of the
// two lists is empty throughout. Update reports ErrShardSize when a shard of newDatashards is of
// another length than the block. Update reports ErrInvalidInput when a shard that newDatashards
// changed is missing from shards, or when a parity shard is missing.
func (rs *reedSolomon) Update(shards [][]byte, newDatashards [][]byte) error {
	if len(shards) != rs.totalShards {
		return ErrTooFewShards
	}
	if len(newDatashards) != rs.dataShards {
		return ErrTooFewShards
	}
	if err := checkShards(shards, true); err != nil {
		return err
	}
	if err := checkShards(newDatashards, true); err != nil {
		return err
	}
	size := shardSize(shards)
	if err := rs.updateLengthsError(shards, newDatashards, size); err != nil {
		return err
	}
	rs.updateParityShards(shards[:rs.dataShards], newDatashards, shards[rs.dataShards:], size)
	return nil
}

// updateParityShards takes the parity shards of outputs from their old bytes to the new ones. The
// shard oldinputs[c] holds the bytes the block had and newinputs[c] the bytes it has now. Only a
// shard that changed is handed to the call, which an empty shard tells apart. The bytes of the block
// are cut into ranges by the rule of [reedSolomon.splitUpdate]. One goroutine takes the whole block
// of its range. A goroutine of its own also codes the bytes behind the whole ranges.
func (rs *reedSolomon) updateParityShards(oldinputs, newinputs, outputs [][]byte, size int) {
	if len(outputs) == 0 {
		return
	}
	chunk, split := rs.splitUpdate(size)
	if !split {
		rs.updateRange(oldinputs, newinputs, outputs, 0, size)
		return
	}
	var wg sync.WaitGroup
	for start := 0; start < size; start += chunk {
		end := min(start+chunk, size)
		wg.Go(func() { rs.updateRange(oldinputs, newinputs, outputs, start, end) })
	}
	wg.Wait()
}

// updateRange takes the parity of the bytes between start and stop of every data shard that changed,
// which is the work one goroutine of [reedSolomon.updateParityShards] does. The old bytes of a shard
// are turned into the difference of the two versions as they are read. A byte is therefore turned
// around exactly once, even where the block of one call is coded by several goroutines.
func (rs *reedSolomon) updateRange(oldinputs, newinputs, outputs [][]byte, start, stop int) {
	scratch := gf256ScratchTake(1, len(outputs))
	defer scratch.put()
	coefs := scratch.coefs
	inputs := scratch.inputs
	for c, changed := range newinputs {
		if len(changed) == 0 {
			continue
		}
		// The parity of a shard that changed by a difference is the old parity of the shard, with the
		// parity of that difference added. The old shard is therefore turned into the difference and
		// consumed by it.
		oldin := oldinputs[c]
		xorSlices(rs.xors, oldin[start:stop], changed[start:stop])
		for o := range outputs {
			coefs[o] = rs.parity[o][c]
		}
		inputs[0] = oldin
		rs.kern.codeOther(coefs, inputs, outputs, start, stop, false)
	}
}

// updateLengthsError reports why Update cannot code shards with newDatashards at the shard length
// size, or nil when it can. Every shard the kernel reads must hold exactly size bytes, because
// neither the generated kernels nor the portable one check a length again. A data shard without a
// new version takes no part in the update, so its length does not matter.
func (rs *reedSolomon) updateLengthsError(shards, newDatashards [][]byte, size int) error {
	for i, changed := range newDatashards {
		switch {
		case len(changed) == 0:
		case len(changed) != size:
			return ErrShardSize
		case len(shards[i]) != size:
			return ErrInvalidInput
		}
	}
	for p := rs.dataShards; p < rs.totalShards; p++ {
		if len(shards[p]) != size {
			return ErrInvalidInput
		}
	}
	return nil
}

// Split cuts the bytes of data into the shards of the shape and returns the data shards followed by
// the parity shards. The shards are views into memory the caller must therefore keep unchanged while
// it holds them.
//
// A shard holds the length of data divided by the number of data shards, rounded up. The last data
// shard therefore holds the last bytes of the block followed by zeros, and Split writes those zeros
// here. Where the capacity of data reaches past the block, that room becomes the shards behind the
// block. A caller that encodes block after block into one reused buffer therefore pays nothing for
// those shards. The room the whole block needs is the shard size times the total shard count. Where
// the capacity does not reach that far, Split allocates the shards the buffer cannot hold, with
// AllocAligned. Split copies the few bytes of a block that is short of a full shard into the first of
// those shards.
//
// A block whose shard size is a multiple of the page size puts the same byte of every shard into the
// same sets of every cache. Split lays the shards of such a block apart as the rule of [strideGap]
// asks. A shard size that the cache line does not divide leaves the shards behind the first one off a
// line start. Split lays the parity shards of such a block apart on line starts too, as [linedApart]
// and [lineShardStride] ask. Only the parity shards move, except that [WithSpacedShards] moves every
// shard in the first case.
//
// Both layouts reach past the shard size times the total shard count. Split therefore takes any part of
// the capacity of data as its own. A caller that keeps bytes of its own behind the block cuts the capacity
// first, as data[:len(data):end] does. Where the capacity does not reach far enough, Split keeps every
// shard back to back.
//
// Split reports ErrShortData when data holds no byte.
func (rs *reedSolomon) Split(data []byte) ([][]byte, error) {
	if len(data) == 0 {
		return nil, ErrShortData
	}
	if rs.totalShards == 1 {
		return [][]byte{data}, nil
	}

	blockLen := len(data)
	per := perShard(blockLen, rs.dataShards)

	// A block whose shard size is a multiple of the page size competes with itself for the cache sets
	// its shards share, so its shards go a padding distance apart. A codec built with
	// [WithSpacedShards] also moves the data shards above the first one, which copies the data shards
	// onto their start. The layout without that request moves the parity shards only. Both need the
	// capacity of data to reach past their last shard, and the layout behind them, which is the
	// back-to-back one below, stands where neither does.
	if gap := strideGap(per, rs.totalShards); gap != 0 && rs.spacing != spaceBack {
		if rs.spacing == spaceAll && rs.spacedEnd(per, per+gap, per+gap, gap) <= cap(data) {
			return rs.splitApart(data, blockLen, per, per+gap, per+gap, gap), nil
		}
		if rs.spacedEnd(per, per, per+gap, gap) <= cap(data) {
			return rs.splitApart(data, blockLen, per, per, per+gap, gap), nil
		}
	}

	// A shard size that the cache line does not divide leaves every shard after the first one some bytes
	// off a line start. A kernel of the package reads a shard and writes a shard from the start of the
	// shard. A start in the middle of a line therefore makes the kernel touch that line twice. The
	// parity shards of such a block go to starts that a line begins at, which copies no byte, because
	// the coding call is what fills them.
	// The data shards keep the position the buffer gives them, also under WithSpacedShards: moving them
	// copies every data byte, and that copy costs more than the aligned reads gain. The room the layout
	// needs stands inside the capacity the block leaves behind it for the parity shards anyway, and the
	// back-to-back layout below stands where it does not.
	if rs.spacing != spaceBack && rs.parityShards > 0 && linedApart(per, rs.totalShards) {
		stride := lineShardStride(per)
		head := alignedHead(data, rs.dataShards*per)
		if rs.spacedEnd(per, per, stride, head) <= cap(data) {
			return rs.splitApart(data, blockLen, per, per, stride, head), nil
		}
	}

	// room is the buffer as far as its capacity and the shards of the shape reach, with the bytes
	// past the block cleared of whatever the buffer held before. The shards of the shape need at
	// least blockLen bytes, so room always holds the whole block.
	room := data[:min(cap(data), rs.totalShards*per)]
	clear(room[blockLen:])
	inRoom := len(room) / per

	shards := make([][]byte, rs.totalShards)
	for i := range inRoom {
		start := i * per
		shards[i] = room[start : start+per : start+per]
	}
	if inRoom < rs.totalShards {
		// The shards the buffer cannot hold get memory of their own. The bytes of the block behind
		// the last whole shard of room are fewer than one shard holds, so they all go into the
		// first of these shards.
		own := AllocAligned(rs.totalShards-inRoom, per)
		if rest := inRoom * per; rest < blockLen {
			copy(own[0], room[rest:blockLen])
		}
		copy(shards[inRoom:], own)
	}
	return shards, nil
}

// spacedEnd is the byte one past the last shard of the layout [reedSolomon.splitApart] cuts out of the
// buffer of a block. The data shards are dataStride bytes apart, and the parity shards are parStride
// bytes apart. The first parity shard starts head bytes after the byte the last data shard ends on. per
// is the bytes one shard holds. A layout can only be laid out in a buffer whose capacity reaches that far.
func (rs *reedSolomon) spacedEnd(per, dataStride, parStride, head int) int {
	lastData := (rs.dataShards-1)*dataStride + per
	firstParity := lastData + head
	return firstParity + (rs.parityShards-1)*parStride + per
}

// splitApart cuts the block data holds into the shards of the shape inside the capacity of data. The
// data shards sit dataStride bytes apart, and the parity shards sit parStride bytes apart. The first
// parity shard starts head bytes after the byte the last data shard ends on. The data shards carry the
// same padding as the parity shards where the caller asked for every shard to move, which is where
// dataStride is more than per. The caller has checked that the capacity of data reaches the end
// spacedEnd gives for these arguments.
//
// Data shard 0 keeps the head of the buffer. Every data shard above it is copied onto its start, the
// highest one first, so that no shard is written over before its own bytes have moved. Every parity
// shard is cleared of what the buffer held where the shard now sits. The part of the last data shard
// that lies behind the end of the block is cleared too. The bytes of head stand between the last data
// shard and the first parity shard, and no shard reaches them.
func (rs *reedSolomon) splitApart(data []byte, blockLen, per, dataStride, parStride, head int) [][]byte {
	buf := data[:rs.spacedEnd(per, dataStride, parStride, head)]
	lastData := (rs.dataShards-1)*dataStride + per
	if dataStride > per {
		for i := rs.dataShards - 1; i > 0; i-- {
			start := i * dataStride
			copy(buf[start:start+per], data[i*per:min((i+1)*per, blockLen)])
		}
	}

	shards := make([][]byte, rs.totalShards)
	for i := range rs.dataShards {
		start := i * dataStride
		shards[i] = buf[start : start+per : start+per]
	}
	// The last data shard carries the bytes the block is short of a whole shard, which the block never
	// wrote here and the buffer holds from the block before it.
	tail := lastData - per + max(blockLen-(rs.dataShards-1)*per, 0)
	clear(buf[tail:lastData])
	for i := range rs.parityShards {
		start := lastData + head + i*parStride
		shard := buf[start : start+per : start+per]
		clear(shard)
		shards[rs.dataShards+i] = shard
	}
	return shards
}

// Join writes outSize bytes of the block that the data shards of shards hold to dst. This is the
// inverse of Split, and only the data shards are read.
//
// Join reports ErrInvalidInput when outSize is negative. Join reports ErrTooFewShards when shards holds
// fewer than the data shards of the shape. Join reports
// ErrReconstructRequired when a data shard that holds part of the requested bytes is nil or empty. Join reports
// ErrShortData when the data shards together hold fewer than outSize bytes, which a missing data shard
// leaves out. ReconstructData fills such a shard in. The error of dst on its first short write is the
// error of the call.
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
	if rs.cache == nil {
		return invert(rs.validRows(valid))
	}
	key := patternKey(rs.totalShards, valid)
	inverse, claimed := rs.cache.lookup(key)
	if !claimed {
		return inverse, nil
	}
	// The deferred release hands the claim back even when the inversion fails. A pattern whose rows
	// cannot be inverted would otherwise stay claimed.
	defer rs.cache.release(key)
	inverse, err := invert(rs.validRows(valid))
	if err != nil {
		return nil, err
	}
	rs.cache.store(key, inverse)
	return inverse, nil
}

// validRows returns the coding matrix rows of the shards that valid names, one row per data shard.
// decodeMatrix builds this list only when it inverts the rows. A rebuild of a cached pattern allocates
// no list.
func (rs *reedSolomon) validRows(valid []int) matrix {
	rows := make(matrix, rs.dataShards)
	for r, index := range valid {
		rows[r] = rs.m[index]
	}
	return rows
}

// code multiplies coefs with inputs into outputs through the kernel, over the first size bytes of
// each shard, which is the one length that the check of the caller found. Where [reedSolomon.splitRange]
// leaves room for more than one range, it cuts that byte range into ranges of that size and lets one
// goroutine code each range of every shard. The kernel reads the inputs and writes the outputs of the
// range it is given, so the goroutines share no byte.
//
// A coding whose every coefficient is 1 and whose outputs the call clears is a copy rather than a
// multiply, which [onesCoding] answers for; see [codeOnes].
func (rs *reedSolomon) code(coefs []byte, inputs, outputs [][]byte, size int, clear bool) {
	chunk, split := rs.splitRange(size)
	call := codingCall{rs: rs, coefs: coefs, inputs: inputs, outputs: outputs, clear: clear,
		ones: onesCoding(coefs, inputs, outputs, clear)}
	call.spread(chunk, split, size)
}

// codingCall is one coding call of the codec: the coefficients and the shard lists of the whole call,
// and the code that runs each byte range of it.
type codingCall struct {
	rs              *reedSolomon
	coefs           []byte
	inputs, outputs [][]byte
	clear           bool
	// ones marks a coding of plain copies; see [codeOnes]. other runs the kernels of the shape of the
	// call rather than the one New built; see [reedSolomon.codeMatrix].
	ones, other bool
}

// run codes the bytes [start, stop) of every shard of the call.
func (c codingCall) run(start, stop int) {
	switch {
	case c.ones:
		codeOnes(c.inputs, c.outputs, start, stop)
	case c.other:
		c.rs.kern.codeOther(c.coefs, c.inputs, c.outputs, start, stop, c.clear)
	default:
		c.rs.kern.code(c.coefs, c.inputs, c.outputs, start, stop, c.clear)
	}
}

// spread shares the size bytes of the call out over goroutines. chunk and split are the answer of the
// rule that cuts those bytes. Where the rule says one range, the goroutine that made the call codes all
// of it; otherwise one goroutine codes each range of chunk bytes. The receiver is a value, so a call
// that does not split allocates nothing.
func (c codingCall) spread(chunk int, split bool, size int) {
	if !split {
		c.run(0, size)
		return
	}
	var wg sync.WaitGroup
	for start := 0; start < size; start += chunk {
		end := min(start+chunk, size)
		wg.Go(func() { c.run(start, end) })
	}
	wg.Wait()
}

// codeMatrix multiplies a matrix other than the parity rows of the encoder. The multiply covers the
// first size bytes of each shard, which is the one length the check of the caller found. A rebuild, a
// partial update and the incremental decoding of a block all take their coefficients from somewhere
// else than the parity of the encoder. The codec therefore chooses the kernels of the shape of the
// call, rather than the kernels that New built. split is the rule that cuts the byte range of the
// call, which the call names because the three of them share their bytes out slightly differently; see
// [reedSolomon.splitRange].
//
// A coding whose every coefficient is 1 and whose outputs the call clears is a copy rather than a
// multiply, which [onesCoding] answers for; see [codeOnes].
func (rs *reedSolomon) codeMatrix(coefs []byte, inputs, outputs [][]byte, size int, clear bool,
	split func(size int) (int, bool)) {
	chunk, ok := split(size)
	call := codingCall{rs: rs, coefs: coefs, inputs: inputs, outputs: outputs, clear: clear,
		ones: onesCoding(coefs, inputs, outputs, clear), other: true}
	call.spread(chunk, ok, size)
}

// perShard is the bytes one shard of a block holds when dataShards shards must carry blockLen bytes.
func perShard(blockLen, dataShards int) int {
	return ceilDiv(blockLen, dataShards)
}

// ceilDiv is a divided by b, rounded up.
func ceilDiv(a, b int) int {
	return (a + b - 1) / b
}

// flatRows lays the rows of a matrix out in one slice, row by row, which is the form the kernel
// takes a matrix in. The caller hands rows that are all as wide as the first one. A matrix of no rows
// holds no byte to lay out, and the answer is an empty slice.
func flatRows(rows [][]byte) []byte {
	if len(rows) == 0 {
		return nil
	}
	coefs := make([]byte, 0, len(rows)*len(rows[0]))
	for _, row := range rows {
		coefs = append(coefs, row...)
	}
	return coefs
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
