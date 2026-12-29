package reedsolomon

import (
	"bytes"
	"crypto/sha256"
	"flag"
	"fmt"
	"math/bits"
	"slices"
	"testing"
)

// The records of the shapes that a MinIO erasure set can use, which the writer in
// testdata/minio_shapes_writer_test.go made upstream compute.
// The cases, the generator and the calls are in minio_shapes_shared_test.go, which the writer
// compiles too.
//
// A MinIO erasure set has at most 16 drives and allows at most half of them as parity. The shapes
// are those of 1 to 15 data shards and 1 to 8 parity shards with no more parity than data: 64
// shapes. For every one of the 64 shapes the file holds the parity that Encode answers with at six
// shard sizes. One of the six sizes is the size one shard of a 1 MiB block has. The file holds the
// bytes that ReconstructData and Reconstruct write for every loss pattern of one shard and of two
// shards. The file holds those bytes for a sample of the loss patterns of three shards. The file
// holds those bytes for one loss pattern that loses more shards than the shape has parity.
//
// The bytes a call read are not in the file: minioShapeFill builds them here and in the writer the
// same way, so a record holds only the answer. A rebuild record holds the digest of the whole shard
// list as the caller sees it after the call. Two things fail such a record. The first is a shard the
// call wrote when the call should have left the shard alone. The second is a shard the call left
// empty when the call should have filled the shard.
//
// The file lies under testdata of this directory, so no build of the package compiles anything
// there. A copy of the package that travels without the file skips these tests.

// minioShapesFile is the record file, relative to this directory, and minioShapeMagic the bytes that
// start it. The minioShapesPath flag names another file, which is how a run replays a file it just
// wrote.
const minioShapesFile = "testdata/minio_shapes.bin"

var minioShapesPath = flag.String("minio-shapes", "",
	"the path of the MinIO shape record file, which the writer writes and the replay reads")

// minioShapeCodec is the codec of a shape as the package builds it: New of the shape with no option.
// The run of the portable kernel hands the codec the plain Go multiply instead of the kernel that
// New picked. The same records then answer on the table the CPU picked and on the kernel that needs
// no instruction set beyond the base of the target.
func minioShapeCodec(data, parity int, portable bool) Encoder {
	enc, err := New(data, parity)
	if err != nil {
		panic(fmt.Sprintf("the shape %dx%d does not build: %v", data, parity, err))
	}
	if !portable {
		return enc
	}
	rs, ok := enc.(*reedSolomon)
	if !ok {
		panic(fmt.Sprintf("the codec of %dx%d is of another type, %T", data, parity, enc))
	}
	rs.kern = tableKernel{}
	return rs
}

// minioShapeShardValue is the value of one stored shard: nothing, its bytes where the file holds
// them, or its digest where the shard is too big for the bytes.
type minioShapeShardValue struct {
	isNil bool
	recordBytes
}

// matches says whether a shard is the value of the record. A record that holds nothing matches only a
// nil shard, and a record that holds bytes or a digest never matches a nil shard.
func (v minioShapeShardValue) matches(shard []byte) bool {
	if v.isNil {
		return shard == nil
	}
	return shard != nil && v.recordBytes.matches(shard)
}

// kind names how the record stored a shard, for a failure message.
func (v minioShapeShardValue) kind() string {
	switch {
	case v.isNil:
		return "nothing"
	case v.digest:
		return "digest"
	default:
		return "bytes"
	}
}

// minioShapeRecord is one record of the file: the call it states and what upstream answered for it.
type minioShapeRecord struct {
	kind    byte
	shape   int
	size    int
	pattern int
	errCode int
	errText []byte

	// shards are the parity shards of an Encode record.
	shards []minioShapeShardValue
	// parity are the digests of the parity shards of the block of a rebuild group.
	parity [][]byte
	// image is the digest of the shard list a rebuild call left behind.
	image []byte
}

// minioShapeReadShard reads one stored shard of a record.
func minioShapeReadShard(c *recordCursor) minioShapeShardValue {
	switch tag := c.u8(); tag {
	case minioTagNil:
		return minioShapeShardValue{isNil: true}
	case minioTagInline:
		return minioShapeShardValue{recordBytes: recordBytes{bytes: c.take(c.u32())}}
	case minioTagDigest:
		return minioShapeShardValue{recordBytes: recordBytes{digest: true, bytes: c.take(sha256.Size)}}
	default:
		c.failf("shard tag %d", tag)
		return minioShapeShardValue{}
	}
}

// minioShapeReadRecordHead reads the coordinates of a record and the code of the error its call
// answered with.
func minioShapeReadRecordHead(c *recordCursor) minioShapeRecord {
	rec := minioShapeRecord{kind: c.u8(), shape: c.u16(), size: c.u32(), pattern: c.u16()}
	rec.errCode = int(c.u8())
	if rec.errCode == minioShapeErrOther {
		rec.errText = c.take(c.u32())
	}
	return rec
}

// minioShapeReadAnswer reads what the record holds of the answer of its kind, which is the parity of
// the shape for an encode record and a digest for every other kind.
func minioShapeReadAnswer(c *recordCursor, rec *minioShapeRecord, parity int) {
	switch rec.kind {
	case minioKindEncode:
		rec.shards = make([]minioShapeShardValue, parity)
		for i := range rec.shards {
			rec.shards[i] = minioShapeReadShard(c)
		}
	case minioKindBlock:
		rec.parity = make([][]byte, parity)
		for i := range rec.parity {
			rec.parity[i] = c.take(sha256.Size)
		}
	default:
		rec.image = c.take(sha256.Size)
	}
}

// minioShapeHeader is the table the records were written from. The replay reads it from the file,
// so the replay runs over what the writer recorded and not over what this file alone would have
// chosen.
type minioShapeHeader struct {
	inlineLimit int
	sample      int
	shapes      [][2]int
	sizes       [][]int
	rebuild     []int
	overSize    int
	triples     [][]int
}

// minioShapeReadHeader reads the header and checks every part of it against the rules that drew it.
//
// The invariant the test guards: the shapes, the shard sizes and the sampled loss patterns of the
// file are those that the rules of this package give. The replay and the writer therefore agree on
// the call before they compare an answer.
func minioShapeReadHeader(c *recordCursor) minioShapeHeader {
	var h minioShapeHeader
	c.literal(minioShapeMagic)
	h.inlineLimit = c.u32()
	h.sample = c.u32()
	count := c.u32()
	if c.err != nil {
		return h
	}
	if count != minioShapeShapeCount {
		c.failf("the file holds %d shapes, expected %d", count, minioShapeShapeCount)
		return h
	}
	if h.inlineLimit != minioShapeInlineLimit || h.sample != minioShapeSample {
		c.failf("the file stores shards to %d bytes and samples %d triples", h.inlineLimit, h.sample)
		return h
	}
	sizeCount := c.u32()
	if c.err == nil && sizeCount != len(minioShapeBaseSizes)+1 {
		c.failf("the file encodes at %d shard sizes, expected %d", sizeCount, len(minioShapeBaseSizes)+1)
	}
	if c.err != nil {
		return h
	}
	h.shapes = make([][2]int, count)
	h.sizes = make([][]int, count)
	for s := range h.shapes {
		h.shapes[s] = [2]int{c.u16(), c.u16()}
		sizes := make([]int, sizeCount)
		for i := range sizes {
			sizes[i] = c.u32()
		}
		h.sizes[s] = sizes
	}
	rebuildCount := c.u32()
	if c.err == nil && rebuildCount != len(minioShapeRebuildSizes) {
		c.failf("the file rebuilds at %d shard sizes, expected %d", rebuildCount, len(minioShapeRebuildSizes))
	}
	for _, want := range minioShapeRebuildSizes {
		if got := c.u32(); c.err == nil && got != want {
			c.failf("the file rebuilds at %d bytes, expected %d", got, want)
		}
	}
	h.rebuild = minioShapeRebuildSizes
	h.overSize = c.u32()
	if c.err == nil && h.overSize != minioShapeOverSize {
		c.failf("the file loses over the limit at %d bytes, expected %d", h.overSize, minioShapeOverSize)
	}
	if c.err != nil {
		return h
	}
	h.triples = make([][]int, count)
	for s, sp := range h.shapes {
		triples := make([]int, c.u32())
		for i := range triples {
			m := c.u16()
			if c.err == nil && bits.OnesCount(uint(m)) != 3 {
				c.failf("%dx%d: the sampled triple %#x is not three shards", sp[0], sp[1], m)
			}
			triples[i] = m
		}
		if c.err != nil {
			return h
		}
		if want := minioShapeTriples(s, sp[0], sp[1]); !minioShapeEqualInts(triples, want) {
			c.failf("%dx%d: the sampled triples are %v, the rules of the package draw %v",
				sp[0], sp[1], triples, want)
			return h
		}
		h.triples[s] = triples
	}
	for s, sp := range h.shapes {
		if want := minioShapeShapes()[s]; want != sp {
			c.failf("shape %d is %dx%d, the set has %dx%d", s, sp[0], sp[1], want[0], want[1])
			return h
		}
		if want := minioShapeSizes(sp[0]); !minioShapeEqualInts(h.sizes[s], want) {
			c.failf("%dx%d: the shard sizes are %v, the rules of the package give %v",
				sp[0], sp[1], h.sizes[s], want)
			return h
		}
	}
	return h
}

// minioShapeEqualInts says whether two lists of integers hold the same values in the same order.
func minioShapeEqualInts(got, want []int) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i] != want[i] {
			return false
		}
	}
	return true
}

// minioShapeReplay reads the record file and replays every record against the codec of this package,
// on the kernel that the run asks for. It returns the count of records it replayed per kind.
func minioShapeReplay(t *testing.T, portable bool) {
	path := *minioShapesPath
	if path == "" {
		path = minioShapesFile
	}
	data := readRecordFile(t, path, true)
	c := &recordCursor{name: path, data: data}
	header := minioShapeReadHeader(c)
	if c.err != nil {
		t.Fatal(c.err)
	}

	shapes := header.shapes
	// kernelNames are the name of the kernel of every shape, index for index with the shapes.
	kernelNames := make([]string, len(shapes))
	r := &minioShapeRunner{codecOf: func(shape, data, parity int) Encoder {
		enc := minioShapeCodec(data, parity, portable)
		kernelNames[shape] = enc.(*reedSolomon).KernelName()
		return enc
	}}
	counts := make([]int, len(minioKindNames))
	perShape := make([][4]int, len(shapes))
	perErr := make(map[int]int)
	var fails cappedFails
	replayed := 0

	minioShapeSweep(func(got minioShapeCase) bool {
		if c.done() {
			t.Fatalf("the file holds no record %d: %s", replayed, got.name())
		}
		rec := minioShapeReadRecordHead(c)
		if c.err != nil {
			t.Fatalf("record %d: %v", replayed, c.err)
		}
		if rec.kind != got.kind || rec.shape != got.shape || rec.size != got.size ||
			rec.pattern != got.pattern {
			t.Fatalf("record %d names kind %d shape %d size %d pattern %#x, the replay expects %s",
				replayed, rec.kind, rec.shape, rec.size, rec.pattern, got.name())
		}
		sp := shapes[rec.shape]
		if minioShapeReadAnswer(c, &rec, sp[1]); c.err != nil {
			t.Fatalf("record %d: %v", replayed, c.err)
		}
		replayed++
		counts[rec.kind]++

		err, list := r.run(got)
		perErr[minioShapeErrCode(err)]++
		switch rec.kind {
		case minioKindEncode:
			perShape[rec.shape][0]++
		case minioKindRebuildData, minioKindRebuild:
			perShape[rec.shape][1]++
		case minioKindOverData, minioKindOver:
			perShape[rec.shape][2]++
		default:
			perShape[rec.shape][3]++
		}

		if code := minioShapeErrCode(err); code != rec.errCode {
			fails.errorf(t, "%s: the call answered %v, the record holds error code %d (%s)",
				got.name(), err, rec.errCode, minioShapeErrName(rec.errCode))
		} else if code == minioShapeErrOther && !bytes.Equal([]byte(err.Error()), rec.errText) {
			fails.errorf(t, "%s: the call answered %q, the record holds %q",
				got.name(), err.Error(), string(rec.errText))
		}
		switch rec.kind {
		case minioKindEncode:
			for i := sp[0]; i < len(list); i++ {
				if !rec.shards[i-sp[0]].matches(list[i]) {
					fails.errorf(t, "%s: parity shard %d holds %d bytes, the record holds %s",
						got.name(), i-sp[0], len(list[i]), rec.shards[i-sp[0]].kind())
				}
			}
		case minioKindBlock:
			for i := sp[0]; i < len(list); i++ {
				if !bytes.Equal(minioShapeDigest(list[i]), rec.parity[i-sp[0]]) {
					fails.errorf(t, "%s: the parity shard %d of the rebuild block is not the one upstream "+
						"computed, so the records of its group cannot be trusted",
						got.name(), i-sp[0])
				}
			}
		default:
			if !bytes.Equal(minioShapeImageDigest(list), rec.image) {
				fails.errorf(t, "%s: the shard list the call left behind is not the one the record holds",
					got.name())
			}
		}
		return !t.Failed()
	})
	if !c.done() {
		t.Errorf("%s: %d bytes of records were never replayed", path, len(c.data)-c.pos)
	}

	for _, kind := range []byte{minioKindEncode, minioKindBlock, minioKindRebuildData,
		minioKindRebuild, minioKindOverData, minioKindOver} {
		t.Logf("%-36s %6d records", minioKindNames[kind], counts[kind])
	}
	for _, code := range minioShapeErrCodes(perErr) {
		t.Logf("error %-3d %-60s %5d records", code, minioShapeErrName(code), perErr[code])
	}
	for s, sp := range shapes {
		t.Logf("%2dx%-2d encode %2d, rebuild %4d, over the loss limit %2d, block %d, kernel %s",
			sp[0], sp[1], perShape[s][0], perShape[s][1], perShape[s][2], perShape[s][3], kernelNames[s])
	}
	t.Logf("%s: %d records, %d bytes", path, replayed, len(data))
}

// TestMinIOShapeRecordsOnTheCPUKernel replays the records of the shapes that a MinIO erasure set can
// use. The replay runs on the codec that New builds for this CPU, with the kernel that its dispatch
// table picks.
//
// The invariant the test guards: for every shape of a MinIO erasure set and every block shard size,
// this package writes the parity upstream wrote, byte for byte. A shard
// the call was not told to write keeps its bytes.
func TestMinIOShapeRecordsOnTheCPUKernel(t *testing.T) {
	minioShapeReplay(t, false)
}

// TestMinIOShapeRecordsOnThePortableKernel replays the same records on the portable kernel of the
// package.
//
// The invariant the test guards: the portable kernel alone answers the parity and the rebuild of
// every shape with the bytes upstream answered with. A shape without a dispatch row therefore loses
// speed and never correctness.
func TestMinIOShapeRecordsOnThePortableKernel(t *testing.T) {
	minioShapeReplay(t, true)
}

// TestGridShapesAreTheRecordedShapes compares the shapes the benchmarks walk with the shapes of the
// records. The two lists stand in two files, because the benchmark file also runs inside a copy of
// upstream, which has no records.
func TestGridShapesAreTheRecordedShapes(t *testing.T) {
	if want := minioShapeShapes(); !slices.Equal(benchGridShapes, want) {
		t.Errorf("the benchmarks walk %v, and the records hold %v", benchGridShapes, want)
	}
}
