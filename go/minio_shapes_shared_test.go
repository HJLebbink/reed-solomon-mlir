// The shared half of the MinIO shape comparison: the shapes, the shard sizes, the loss patterns,
// the generator of the data shards, and the calls of a sweep. Two tests compile this file: the
// replay test in minio_shapes_test.go and the writer in testdata/minio_shapes_writer_test.go. The
// writer runs inside a copy of the upstream package and records what that package answers. The
// replay rebuilds the same calls in this package and compares the answers.
//
// The writer copies this file into the upstream package, so the file uses only the exported API and
// names that upstream does not use. The codec of a shape is the one part that differs, so the
// writer and the replay each hand minioShapeRunner the function that builds it.

package reedsolomon

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"hash"
	"math/bits"
)

// The constants of the record file:
//
//   - minioShapeMagic starts the file.
//   - minioShapeInlineLimit is the largest shard that the file stores as whole bytes.
//   - minioShapeSample is the count of triple loss patterns sampled per shape.
//   - minioShapeShapeCount is the count of shapes of the set.
const (
	minioShapeMagic       = "RSMINIO1"
	minioShapeInlineLimit = 64
	minioShapeSample      = 4
	minioShapeShapeCount  = 64
)

// minioShapeBlock is the size of one block of an object, in bytes. The block is what MinIO encodes at
// a time, and its size sets the fifth shard size of a shape.
const minioShapeBlock = 1 << 20

// minioShapeDrawTries is the count of times a seeded draw repeats before it gives up on a pattern.
const minioShapeDrawTries = 1000

// The kinds of record the file holds.
const (
	minioKindEncode byte = iota + 1
	minioKindRebuildData
	minioKindRebuild
	minioKindOverData
	minioKindOver
	minioKindBlock
)

// minioKindNames names every kind for a report and for a failure message.
var minioKindNames = []string{
	minioKindEncode:      "Encode",
	minioKindRebuildData: "ReconstructData",
	minioKindRebuild:     "Reconstruct",
	minioKindOverData:    "ReconstructData over the loss limit",
	minioKindOver:        "Reconstruct over the loss limit",
	minioKindBlock:       "parity of the rebuild block",
}

// minioShapeKinds and minioShapeOverKinds are the rebuild kinds of a shape in the order the file
// holds them. The first kind is the call that fills the data shards only, and the second is the call
// that fills every shard.
var (
	minioShapeKinds     = []byte{minioKindRebuildData, minioKindRebuild}
	minioShapeOverKinds = []byte{minioKindOverData, minioKindOver}
)

// minioShapeBaseSizes are the shard sizes every shape has besides the size of a block shard. The
// pair 63 and 64 is one short of and exactly a whole vector of every target, and 65 is one past it.
var minioShapeBaseSizes = []int{1, 63, 64, 65, 4096}

// minioShapeRebuildSizes are the two shard sizes a rebuild is recorded with: one short of a whole
// vector of every target and one that is a page.
var minioShapeRebuildSizes = []int{63, 4096}

// minioShapeOverSize is the shard size of the record that loses one shard more than the parity count.
const minioShapeOverSize = 4096

// The tags of a stored shard.
const (
	minioTagNil    byte = 0
	minioTagInline byte = 1
	minioTagDigest byte = 2
)

// The roles a seeded stream of bytes plays, which keep the streams of the inputs of one shape apart.
const (
	minioRoleData   byte = iota + 1 // a data shard of a block
	minioRoleTriple                 // one shard index of a sampled triple
	minioRoleOver                   // one shard index of the over loss pattern
)

// minioShapeErrs is the error table of the records. Index 0 is no error, and every other entry is an
// error variable that both packages define and that a call may answer with. A record stores the index, and
// the replay compares with errors.Is, so a joined error is found by its sentinel.
var minioShapeErrs = []error{
	nil,
	ErrTooFewShards,
	ErrShardNoData,
	ErrShardSize,
	ErrInvalidShardSize,
	ErrInvShardNum,
	ErrMaxShardNum,
	ErrNotSupported,
	ErrInvalidInput,
	ErrShortData,
	ErrReconstructRequired,
	ErrReconstructMismatch,
	ErrInvShardCombo,
}

// minioShapeErrOther is the code of an error that is none of the errors above, whose message the
// record then carries.
const minioShapeErrOther = 255

// minioShapeErrCode is the code of an error: its index in the error table, or minioShapeErrOther
// where the error is none of the errors the table names.
func minioShapeErrCode(err error) int {
	if err == nil {
		return 0
	}
	for i := 1; i < len(minioShapeErrs); i++ {
		if errors.Is(err, minioShapeErrs[i]) {
			return i
		}
	}
	return minioShapeErrOther
}

// minioShapeErrName names an error code of a record for a report.
func minioShapeErrName(code int) string {
	switch {
	case code == 0:
		return "no error"
	case code == minioShapeErrOther:
		return "an error the table does not name"
	case code < len(minioShapeErrs):
		return minioShapeErrs[code].Error()
	}
	return "an unknown code"
}

// minioShapeErrCodes is the error codes of a count map, in the order of the codes.
func minioShapeErrCodes(perErr map[int]int) []int {
	codes := make([]int, 0, len(perErr))
	for code := range perErr {
		codes = append(codes, code)
	}
	for i := 1; i < len(codes); i++ {
		for j := i; j > 0 && codes[j] < codes[j-1]; j-- {
			codes[j], codes[j-1] = codes[j-1], codes[j]
		}
	}
	return codes
}

// minioShapeShapes lists the shapes of the set: 1 to 15 data shards, 1 to 8 parity shards, and never
// more parity shards than data shards. The two counts together stay within the 16 drives of an
// erasure set, which is what keeps the count of shapes at 64.
func minioShapeShapes() [][2]int {
	shapes := make([][2]int, 0, minioShapeShapeCount)
	for data := 1; data <= 15; data++ {
		for parity := 1; parity <= 8; parity++ {
			if parity > data || data+parity > 16 {
				continue
			}
			shapes = append(shapes, [2]int{data, parity})
		}
	}
	return shapes
}

// minioShapeSizes are the shard sizes Encode is recorded with for a shape. The list holds the sizes that
// every shape shares and the size of one shard of a 1 MiB block. The size of a block shard is the block
// divided by the data shards and rounded up, which is how the split of a block computes it.
func minioShapeSizes(data int) []int {
	sizes := make([]int, 0, len(minioShapeBaseSizes)+1)
	sizes = append(sizes, minioShapeBaseSizes...)
	return append(sizes, (minioShapeBlock+data-1)/data)
}

// minioShapeDraw is the candidate of one draw of a seeded stream: the value in [0, total) that the
// label names. The 16 label bytes hold five fields. They hold the role of the stream, the index of the
// shape, and the index of the draw within a pattern. They also hold the number of the attempt and the count
// of shards of the block.
func minioShapeDraw(role byte, shape, pick, attempt, total int) int {
	var label [16]byte
	label[0] = role
	binary.LittleEndian.PutUint16(label[1:], uint16(shape))
	binary.LittleEndian.PutUint16(label[3:], uint16(pick))
	binary.LittleEndian.PutUint32(label[5:], uint32(attempt))
	binary.LittleEndian.PutUint16(label[9:], uint16(total))
	sum := sha256.Sum256(label[:])
	return int(binary.BigEndian.Uint64(sum[:8]) % uint64(total))
}

// minioShapeDrawSet draws want patterns in which count distinct shards of a block of total shards
// are lost, with the seeded stream that role and shape name. It repeats the draw
// minioShapeDrawTries times and answers nil when a pattern still held a shard twice. Its caller
// then reports the record set as broken.
func minioShapeDrawSet(role byte, shape, total, count, want int) []int {
	out := make([]int, 0, want)
	seen := make(map[int]bool, want)
	for attempt := 0; len(out) < want; attempt++ {
		if attempt == minioShapeDrawTries {
			return nil
		}
		mask := 0
		for pick := 0; pick < count; pick++ {
			mask |= 1 << minioShapeDraw(role, shape, pick, attempt, total)
		}
		if bits.OnesCount(uint(mask)) != count || seen[mask] {
			continue
		}
		seen[mask] = true
		out = append(out, mask)
	}
	return out
}

// minioShapeTriples are the sampled loss patterns of three lost shards of a shape. A shape with
// fewer than three parity shards loses at most two, so it has no triple.
func minioShapeTriples(shape, data, parity int) []int {
	if parity < 3 {
		return nil
	}
	return minioShapeDrawSet(minioRoleTriple, shape, data+parity, 3, minioShapeSample)
}

// minioShapeOverPattern is the loss pattern of the record that loses one shard more than the shape
// has parity shards, drawn with the seeded stream of the shape.
func minioShapeOverPattern(shape, data, parity int) int {
	set := minioShapeDrawSet(minioRoleOver, shape, data+parity, parity+1, 1)
	if len(set) != 1 {
		return -1
	}
	return set[0]
}

// minioShapePatterns are the loss patterns a rebuild is recorded with for a shape, in the order the file
// holds them. Every single shard of the block comes first, then every pair of shards, then the sampled
// triples.
func minioShapePatterns(shape, data, parity int) []int {
	total := data + parity
	patterns := make([]int, 0, total*(total+1)/2+minioShapeSample)
	for i := 0; i < total; i++ {
		patterns = append(patterns, 1<<i)
	}
	for i := 0; i < total; i++ {
		for j := i + 1; j < total; j++ {
			patterns = append(patterns, 1<<i|1<<j)
		}
	}
	return append(patterns, minioShapeTriples(shape, data, parity)...)
}

// minioShapeCase names one recorded call: its kind, the index of the shape in the shape table, the
// shard size of the block and the bit mask of the lost shards.
type minioShapeCase struct {
	kind    byte
	shape   int
	size    int
	pattern int
}

// name says the case in a failure message.
func (c minioShapeCase) name() string {
	kind := "record"
	if int(c.kind) < len(minioKindNames) && minioKindNames[c.kind] != "" {
		kind = minioKindNames[c.kind]
	}
	shapes := minioShapeShapes()
	return fmt.Sprintf("%s %dx%d size %d pattern %#04x", kind,
		shapes[c.shape][0], shapes[c.shape][1], c.size, c.pattern)
}

// minioShapeSweep walks every case of the record set, in the order the file holds them, and calls
// visit for each. It stops when visit reports false.
//
// The order is part of the file. The replay compares the coordinates of every record with what this walk
// hands it. A rule that changed on one side only therefore shows up as a mismatch instead of as silence.
func minioShapeSweep(visit func(c minioShapeCase) bool) {
	shapes := minioShapeShapes()
	for s, sp := range shapes {
		for _, size := range minioShapeSizes(sp[0]) {
			if !visit(minioShapeCase{kind: minioKindEncode, shape: s, size: size}) {
				return
			}
		}
	}
	for s, sp := range shapes {
		for _, size := range minioShapeRebuildSizes {
			if !visit(minioShapeCase{kind: minioKindBlock, shape: s, size: size}) {
				return
			}
			for _, kind := range minioShapeKinds {
				for _, mask := range minioShapePatterns(s, sp[0], sp[1]) {
					if !visit(minioShapeCase{kind: kind, shape: s, size: size, pattern: mask}) {
						return
					}
				}
			}
		}
	}
	for s, sp := range shapes {
		for _, kind := range minioShapeOverKinds {
			mask := minioShapeOverPattern(s, sp[0], sp[1])
			if !visit(minioShapeCase{kind: kind, shape: s, size: minioShapeOverSize, pattern: mask}) {
				return
			}
		}
	}
}

// minioShapeFill fills dst with the bytes of the seeded stream that the role, the shape, the shard size
// and the shard index name. The stream is the SHA-256 digest of the label with a block counter, one digest
// per 32 bytes. The writer of the records and the test that replays them fill every input shard this way,
// which is why the file carries no input bytes.
func minioShapeFill(dst []byte, role byte, shape, size, shardIdx int) {
	var label [16]byte
	label[0] = role
	binary.LittleEndian.PutUint16(label[1:], uint16(shape))
	binary.LittleEndian.PutUint32(label[3:], uint32(size))
	binary.LittleEndian.PutUint16(label[7:], uint16(shardIdx))
	for block := 0; len(dst) > 0; block++ {
		binary.LittleEndian.PutUint32(label[9:], uint32(block))
		sum := sha256.Sum256(label[:])
		dst = dst[copy(dst, sum[:]):]
	}
}

// minioShapeImage writes the shard list of a case into the hash handed to it. The hash takes the count of
// shards, and then a marker of whether each shard holds anything, its length, and its bytes. The capacity
// of a shard is left out. A codec that reuses the room a caller handed may hand back more room than the
// shard uses. The room a call allocated is not what the records compare.
func minioShapeImage(list [][]byte, h hash.Hash) {
	var head [2]byte
	binary.LittleEndian.PutUint16(head[:], uint16(len(list)))
	h.Write(head[:])
	var field [5]byte
	for _, shard := range list {
		clear(field[:])
		if shard != nil {
			field[0] = 1
			binary.LittleEndian.PutUint32(field[1:], uint32(len(shard)))
		}
		h.Write(field[:])
		if shard != nil {
			h.Write(shard)
		}
	}
}

// minioShapeImageDigest is the SHA-256 digest of a shard list as a caller sees it after a call.
func minioShapeImageDigest(list [][]byte) []byte {
	h := sha256.New()
	minioShapeImage(list, h)
	return h.Sum(nil)
}

// minioShapeDigest is the SHA-256 digest of the bytes of one shard.
func minioShapeDigest(p []byte) []byte {
	sum := sha256.Sum256(p)
	return sum[:]
}

// minioShapeRunner makes the calls of a sweep. It holds the codec of the shape the sweep is at and
// the block of the group it is in, so that the bytes of one group are built once.
type minioShapeRunner struct {
	// codecOf builds the codec of the shape of index shape, which has data data shards and parity
	// parity shards. The writer and the replay each hand the runner their own.
	codecOf func(shape, data, parity int) Encoder
	// codec is the codec of the shape below, or nil before the first call of a sweep.
	codec Encoder
	// shape and size name the block, and size is -1 before the first block of a shape.
	shape, size int
	// block is the block of the group: the data shards that minioShapeFill fills and the parity
	// shards that the codec computed for them.
	block [][]byte
}

// use returns the codec of a case and the block of its group, and builds what the sweep has not
// built yet for them.
func (r *minioShapeRunner) use(c minioShapeCase) (Encoder, [][]byte) {
	sp := minioShapeShapes()[c.shape]
	if r.codec == nil || r.shape != c.shape {
		r.codec = r.codecOf(c.shape, sp[0], sp[1])
		r.block, r.shape, r.size = nil, c.shape, -1
	}
	if r.block == nil || r.size != c.size {
		data, parity, size := sp[0], sp[1], c.size
		block := make([][]byte, data+parity)
		for i := range data {
			block[i] = make([]byte, size)
			minioShapeFill(block[i], minioRoleData, c.shape, size, i)
		}
		for i := data; i < len(block); i++ {
			block[i] = make([]byte, size)
		}
		if err := r.codec.Encode(block); err != nil {
			panic(fmt.Sprintf("the block of %dx%d at %d bytes does not encode: %v", data, parity, size, err))
		}
		r.block, r.size = block, size
	}
	return r.codec, r.block
}

// list is the shard list a case hands its call. The list is the block of the group with the shards that
// the pattern lost left out, and with a copy of every shard that stays. One call therefore cannot write
// into the block that the records of its group still read. An encode call gets parity shards that hold
// nothing yet, because it writes all of them.
func (r *minioShapeRunner) list(c minioShapeCase, freshParity bool) [][]byte {
	_, block := r.use(c)
	sp := minioShapeShapes()[c.shape]
	list := make([][]byte, sp[0]+sp[1])
	for i, shard := range block {
		if c.pattern>>i&1 != 0 {
			continue // a shard the reader lost
		}
		list[i] = make([]byte, len(shard))
		if i < sp[0] || !freshParity {
			copy(list[i], shard)
		}
	}
	return list
}

// run makes the call of a case and returns the error it answered with and the shard list as the
// caller sees it afterwards.
func (r *minioShapeRunner) run(c minioShapeCase) (error, [][]byte) {
	enc, _ := r.use(c)
	switch c.kind {
	case minioKindEncode, minioKindBlock:
		list := r.list(c, true)
		return enc.Encode(list), list
	case minioKindRebuildData, minioKindOverData:
		list := r.list(c, false)
		return enc.ReconstructData(list), list
	case minioKindRebuild, minioKindOver:
		list := r.list(c, false)
		return enc.Reconstruct(list), list
	}
	panic(fmt.Sprintf("no kind %d", c.kind))
}
