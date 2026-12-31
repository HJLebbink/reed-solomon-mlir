// The answers of upstream for the 64 shapes of a MinIO erasure set: encodes, and rebuilds after every loss of one or
// two shards. record_shared_test.go explains the record tests.

package reedsolomon

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math/bits"
	"slices"
	"testing"
)

// minioShapeSample is the count of losses of three shards per shape. All of them would be too many.
const minioShapeSample = 4

// minioShapeBlock is the block of MinIO.
const minioShapeBlock = 1 << 20

const minioShapeDrawTries = 1000

const (
	minioKindEncode byte = iota + 1
	minioKindRebuildData
	minioKindRebuild
	minioKindOverData
	minioKindOver
)

var minioKindNames = []string{
	minioKindEncode:      "Encode",
	minioKindRebuildData: "ReconstructData",
	minioKindRebuild:     "Reconstruct",
	minioKindOverData:    "ReconstructData over the loss limit",
	minioKindOver:        "Reconstruct over the loss limit",
}

// A loss that the shape can repair, and one shard more.
var (
	minioShapeKinds     = []byte{minioKindRebuildData, minioKindRebuild}
	minioShapeOverKinds = []byte{minioKindOverData, minioKindOver}
)

// 63, 64 and 65 lie around the widest vector. The size of a shard of a MinIO block comes on top.
var minioShapeBaseSizes = []int{1, 63, 64, 65, 4096}

var minioShapeRebuildSizes = []int{63, 4096}

const minioShapeOverSize = 4096

// The role keeps the random choices of one shape apart.
const (
	minioRoleData   byte = iota + 1 // the bytes of a data shard
	minioRoleTriple                 // a loss of three shards
	minioRoleOver                   // a loss that is too large
)

// minioShapeShapes lists the shapes with at most 16 shards, and with no more parity shards than data shards and at most
// 8.
func minioShapeShapes() [][2]int {
	var shapes [][2]int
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

func minioShapeSizes(data int) []int {
	return append(slices.Clone(minioShapeBaseSizes), (minioShapeBlock+data-1)/data)
}

// minioShapeDraw returns a random number below total. The arguments fix the number.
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

// minioShapeDrawSet returns want different masks of count lost shards, or nil when it cannot find them.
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

func minioShapeTriples(shape, data, parity int) []int {
	if parity < 3 {
		return nil
	}
	return minioShapeDrawSet(minioRoleTriple, shape, data+parity, 3, minioShapeSample)
}

func minioShapeOverPattern(shape, data, parity int) int {
	set := minioShapeDrawSet(minioRoleOver, shape, data+parity, parity+1, 1)
	if len(set) != 1 {
		return -1
	}
	return set[0]
}

// minioShapePatterns lists all losses of one shard, all of two, and a sample of those of three.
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

// pattern has a bit for every lost shard.
type minioShapeCase struct {
	kind    byte
	shape   int
	size    int
	pattern int
}

func (c minioShapeCase) name() string {
	kind := "record"
	if int(c.kind) < len(minioKindNames) && minioKindNames[c.kind] != "" {
		kind = minioKindNames[c.kind]
	}
	shapes := minioShapeShapes()
	return fmt.Sprintf("%s %dx%d size %d pattern %#04x", kind,
		shapes[c.shape][0], shapes[c.shape][1], c.size, c.pattern)
}

// minioShapeCases keeps the cases of one block together, so that the test codes each block once.
func minioShapeCases() []minioShapeCase {
	var cases []minioShapeCase
	shapes := minioShapeShapes()
	for s, sp := range shapes {
		for _, size := range minioShapeSizes(sp[0]) {
			cases = append(cases, minioShapeCase{minioKindEncode, s, size, 0})
		}
	}
	for s, sp := range shapes {
		for _, size := range minioShapeRebuildSizes {
			for _, kind := range minioShapeKinds {
				for _, mask := range minioShapePatterns(s, sp[0], sp[1]) {
					cases = append(cases, minioShapeCase{kind, s, size, mask})
				}
			}
		}
		for _, kind := range minioShapeOverKinds {
			cases = append(cases, minioShapeCase{kind, s, minioShapeOverSize, minioShapeOverPattern(s, sp[0], sp[1])})
		}
	}
	return cases
}

// minioShapeFill fills dst with random bytes that the other arguments fix.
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

// minioShapeRunner keeps the codec and the block of the case before.
type minioShapeRunner struct {
	codecOf func(shape, data, parity int) Encoder
	codec   Encoder
	// size is -1 before the first block.
	shape, size int
	block       [][]byte
}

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

// list copies the block, because the next cases need it unchanged. With freshParity, the parity shards are zeros.
func (r *minioShapeRunner) list(c minioShapeCase, freshParity bool) [][]byte {
	_, block := r.use(c)
	sp := minioShapeShapes()[c.shape]
	list := make([][]byte, sp[0]+sp[1])
	for i, shard := range block {
		if c.pattern>>i&1 != 0 {
			continue // a lost shard
		}
		list[i] = make([]byte, len(shard))
		if i < sp[0] || !freshParity {
			copy(list[i], shard)
		}
	}
	return list
}

func (r *minioShapeRunner) run(c minioShapeCase) (error, [][]byte) {
	enc, _ := r.use(c)
	switch c.kind {
	case minioKindEncode:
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

func TestMinIOShapeRecords(t *testing.T) {
	minioShapeRecords(t, func(_, data, parity int) Encoder {
		enc, err := New(data, parity)
		if err != nil {
			t.Fatalf("%dx%d: %v", data, parity, err)
		}
		return enc
	})
}

// minioShapeRecords runs the cases on the codecs of codecOf. It also checks that a call changes no shard that it should
// not.
func minioShapeRecords(t *testing.T, codecOf func(shape, data, parity int) Encoder) {
	r := &recordCalls{}
	runner := &minioShapeRunner{codecOf: codecOf}
	for _, c := range minioShapeCases() {
		err, list := runner.run(c)
		r.add(c.name(), err, list)
	}
	r.finish(t, "minio_shapes.sum")
}
