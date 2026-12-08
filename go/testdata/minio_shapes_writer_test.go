// The writer of the records of the 64 shapes that a MinIO erasure set can use. It sits under
// testdata, where the go command builds nothing. A run copies it and go/minio_shapes_shared_test.go
// into a writable copy of the reference package and runs it there:
//
//	cp minio_shapes_writer_test.go ../minio_shapes_shared_test.go <copy>/
//	cd <copy> && go test -run TestWriteMinIOShapeRecords -count=1 -v . -args -minio-shapes=<path>
//
// A MinIO erasure set has at most 16 drives and allows at most half of them as parity, so the shapes
// are those of 1 to 15 data shards and 1 to 8 parity shards with no more parity than data: 64
// shapes. The record file states, for every one of them, the parity that Encode answers with at six
// shard sizes, and the bytes that ReconstructData and Reconstruct write for the loss patterns a
// server meets. The codec of the kernels repository replays the file in go/minio_shapes_test.go.
//
// The bytes a call read are not in the file. minioShapeFill fills the data shards the same way in
// this writer and in the replay test, so a record carries only the answer of a call: the bytes of a
// small shard and the SHA-256 digest of a larger one. A rebuild record carries the digest of the
// whole shard list as the caller sees it after the call, so a shard the call wrote when it should
// have left it alone, and a shard it left empty when it should have filled it, both fail the record.
//
// The layout, with every integer written low byte first:
//
//	"RSMINIO1"                              the magic
//	u32 inlineLimit                         the largest shard the file stores as bytes: 64
//	u32 sample                              the triple loss patterns sampled per shape: 4
//	u32 shapes                              the count of shapes: 64
//	u32 encodeSizes                         the shard sizes Encode is recorded with: 6
//	shapes x (u16, u16, encodeSizes x u32)  data shards, parity shards, shard sizes
//	u32 rebuildSizes                        the shard sizes a rebuild is recorded with: 2
//	rebuildSizes x u32                      those shard sizes
//	u32 overSize                            the shard size of the over loss record
//	shapes x (u32, masks x u16)             the count of sampled triples and their masks
//
// Then the records, in the order minioShapeSweep walks them. Every record starts with the same
// header, which the replay compares with what its own walk hands it:
//
//	u8 kind, u16 shape, u32 size, u16 pattern, u8 errCode
//
// Then the answer of the kind:
//
//	Encode                            the parity shards, each stored as the tag below
//	ReconstructData, Reconstruct      32 x byte, SHA-256 of the shard list after the call
//	over loss                         32 x byte, SHA-256 of the shard list after the call
//	parity of the block               the parity shards, each as 32 x byte
//
// A shard stored as a tag is the byte 0 for a shard that holds nothing, the byte 1 followed by the
// u32 length and the bytes of the shard, or the byte 2 followed by the 32 byte digest of the shard.
// A shard longer than inlineLimit is always stored as a digest.
//
// The shard sizes of a shape are 1, 63, 64, 65 and 4096, and the size one shard of a 1 MiB block has,
// which is 1 MiB divided by the data shards of the shape, rounded up. A rebuild is recorded at 63,
// which is short of a whole vector of every target, and at 4096, which is a page.

package reedsolomon

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"math/bits"
	"os"
	"path/filepath"
	"testing"
)

// minioShapesOut is the path of the record file to write. A plain go test leaves it empty and skips
// the test, so no normal run rewrites a file.
var minioShapesOut = flag.String("minio-shapes", "",
	"the path of the MinIO shape record file to write")

// minioShapeCodec is the codec of a shape as the package builds it: New of the shape with no option.
func minioShapeCodec(data, parity int) Encoder {
	enc, err := New(data, parity)
	if err != nil {
		panic(fmt.Sprintf("the shape %dx%d does not build: %v", data, parity, err))
	}
	return enc
}

// expectedErr is the error that a call of a case must answer with: a pattern that loses no shard
// more than the shape has parity shards rebuilds, a pattern that loses the whole block leaves no
// shard to take the length of the block from, and a pattern that loses more shards than the parity
// count cannot rebuild.
func expectedErr(c minioShapeCase, data, parity int) error {
	lost := bits.OnesCount(uint(c.pattern))
	switch {
	case lost <= parity:
		return nil
	case lost == data+parity:
		return ErrShardNoData
	}
	return ErrTooFewShards
}

// TestWriteMinIOShapeRecords records what the package answers for every shape that a MinIO erasure
// set can use, so that the codec of the kernels repository can be checked against those answers
// instead of against a reading of the documentation.
//
// The person who regenerates the records copies this file into a writable copy of the upstream
// package at the commit the family names, runs the test there with -args -minio-shapes=<path>, and
// commits the file it wrote next to the test that replays it. A plain go test names no file and
// skips, so a normal run never rewrites one.
//
// The invariant the test guards before it writes a byte: a pattern that loses no shard more than the
// shape has parity shards answers with no error, a pattern that loses more answers with the error
// that says so, and a call that rebuilds leaves no shard empty that it was told to fill.
func TestWriteMinIOShapeRecords(t *testing.T) {
	path := *minioShapesOut
	if path == "" {
		t.Skip("pass -args -minio-shapes=<path> to write the MinIO shape record file")
	}
	shapes := minioShapeShapes()
	if len(shapes) != minioShapeShapeCount {
		t.Fatalf("the set holds %d shapes, expected %d", len(shapes), minioShapeShapeCount)
	}
	minioShapeCheckPatterns(t, shapes)

	w := &minioShapeBuffer{}
	counts := make([]int, len(minioKindNames))
	perShape := make([][4]int, len(shapes))
	perErr := make(map[int]int)
	r := &minioShapeRunner{codecOf: func(_, data, parity int) Encoder {
		return minioShapeCodec(data, parity)
	}}

	w.raw([]byte(minioShapeMagic))
	w.u32(minioShapeInlineLimit)
	w.u32(minioShapeSample)
	w.u32(len(shapes))
	w.u32(len(minioShapeBaseSizes) + 1)
	for _, sp := range shapes {
		w.u16(sp[0])
		w.u16(sp[1])
		for _, size := range minioShapeSizes(sp[0]) {
			w.u32(size)
		}
	}
	w.u32(len(minioShapeRebuildSizes))
	for _, size := range minioShapeRebuildSizes {
		w.u32(size)
	}
	w.u32(minioShapeOverSize)
	for s, sp := range shapes {
		triples := minioShapeTriples(s, sp[0], sp[1])
		w.u32(len(triples))
		for _, mask := range triples {
			w.u16(mask)
		}
	}

	minioShapeSweep(func(c minioShapeCase) bool {
		sp := shapes[c.shape]
		err, list := r.run(c)
		counts[c.kind]++
		perErr[minioShapeErrCode(err)]++
		switch c.kind {
		case minioKindEncode:
			perShape[c.shape][0]++
		case minioKindRebuildData, minioKindRebuild:
			perShape[c.shape][1]++
		case minioKindOverData, minioKindOver:
			perShape[c.shape][2]++
		default:
			perShape[c.shape][3]++
		}

		if want := expectedErr(c, sp[0], sp[1]); !errors.Is(err, want) {
			t.Errorf("%s: the call answered %v, expected %v", c.name(), err, want)
		} else if err == nil && minioShapeLeftEmpty(c, sp[0], list) {
			t.Errorf("%s: the call left a shard it was told to fill empty", c.name())
		}
		w.recordHeader(c, err)
		switch c.kind {
		case minioKindEncode:
			for i := sp[0]; i < len(list); i++ {
				w.shard(list[i])
			}
		case minioKindBlock:
			for i := sp[0]; i < len(list); i++ {
				w.bytes(minioShapeDigest(list[i]))
			}
		default:
			w.bytes(minioShapeImageDigest(list))
		}
		return !t.Failed()
	})
	if t.Failed() {
		t.Fatalf("the record file was not written, because a call did not answer as its rules say")
	}

	outPath := filepath.FromSlash(path)
	if dir := filepath.Dir(outPath); dir != "." && dir != "" {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(outPath, w.b, 0o644); err != nil {
		t.Fatal(err)
	}

	for _, kind := range []byte{minioKindEncode, minioKindBlock, minioKindRebuildData,
		minioKindRebuild, minioKindOverData, minioKindOver} {
		t.Logf("%-36s %6d records", minioKindNames[kind], counts[kind])
	}
	for _, code := range minioShapeErrCodes(perErr) {
		t.Logf("error %-3d %-60s %5d records", code, minioShapeErrName(code), perErr[code])
	}
	for s, sp := range shapes {
		t.Logf("%2dx%-2d encode %2d, rebuild %4d, over the loss limit %2d, block %d",
			sp[0], sp[1], perShape[s][0], perShape[s][1], perShape[s][2], perShape[s][3])
	}
	t.Logf("wrote %s: %d bytes", outPath, len(w.b))
	t.Logf("sha256 %x", sha256.Sum256(w.b))
}

// minioShapeLeftEmpty says whether a call that rebuilt left a shard empty that its kind was told to
// fill: the lost data shards for ReconstructData and every lost shard for Reconstruct. A shard the
// caller handed in is never the one that comes out empty, because the list was copied from the block
// of the group before the call.
func minioShapeLeftEmpty(c minioShapeCase, data int, list [][]byte) bool {
	for i := range list {
		if c.pattern>>i&1 == 0 || list[i] != nil {
			continue
		}
		if c.kind == minioKindRebuild || i < data {
			return true
		}
	}
	return false
}

// minioShapeCheckPatterns checks the loss patterns of the record set against the rules that drew
// them, so that a file is never written that the replay cannot rebuild shard by shard: the singles
// and pairs name distinct shards of the block, the sampled triples lose as many shards as the shape
// can lose, and the over loss pattern loses one shard more than that.
func minioShapeCheckPatterns(t *testing.T, shapes [][2]int) {
	for s, sp := range shapes {
		total := sp[0] + sp[1]
		patterns := minioShapePatterns(s, sp[0], sp[1])
		want := total + total*(total-1)/2
		if sp[1] >= 3 {
			want += minioShapeSample
		}
		if len(patterns) != want {
			t.Fatalf("%dx%d: %d loss patterns, expected %d", sp[0], sp[1], len(patterns), want)
		}
		seen := make(map[int]bool, len(patterns))
		for _, mask := range patterns {
			if mask <= 0 || mask>>total != 0 {
				t.Fatalf("%dx%d: the loss pattern %#x is not a set of shards of the block", sp[0], sp[1], mask)
			}
			if seen[mask] {
				t.Fatalf("%dx%d: the loss pattern %#x is there twice", sp[0], sp[1], mask)
			}
			seen[mask] = true
		}
		over := minioShapeOverPattern(s, sp[0], sp[1])
		if over < 0 {
			t.Fatalf("%dx%d: the over loss pattern did not draw", sp[0], sp[1])
		}
		if bits.OnesCount(uint(over)) != sp[1]+1 {
			t.Fatalf("%dx%d: the over loss pattern loses %d shards, expected %d",
				sp[0], sp[1], bits.OnesCount(uint(over)), sp[1]+1)
		}
	}
}

// minioShapeBuffer builds the record file: it appends the integers of the layout low byte first.
type minioShapeBuffer struct {
	b []byte
}

func (w *minioShapeBuffer) u8(v byte) { w.b = append(w.b, v) }

func (w *minioShapeBuffer) u16(v int) {
	var t [2]byte
	binary.LittleEndian.PutUint16(t[:], uint16(v))
	w.b = append(w.b, t[:]...)
}

func (w *minioShapeBuffer) u32(v int) {
	var t [4]byte
	binary.LittleEndian.PutUint32(t[:], uint32(v))
	w.b = append(w.b, t[:]...)
}

func (w *minioShapeBuffer) bytes(p []byte) { w.b = append(w.b, p...) }

func (w *minioShapeBuffer) raw(p []byte) { w.b = append(w.b, p...) }

// recordHeader writes the coordinates of a case and the code of the error its call answered with.
func (w *minioShapeBuffer) recordHeader(c minioShapeCase, err error) {
	w.u8(c.kind)
	w.u16(c.shape)
	w.u32(c.size)
	w.u16(c.pattern)
	code := minioShapeErrCode(err)
	w.u8(byte(code))
	if code == minioShapeErrOther {
		text := []byte(err.Error())
		w.u32(len(text))
		w.bytes(text)
	}
}

// shard writes one shard of a record: nothing where the list holds nothing, the bytes of a shard
// that is short enough to read, and the digest of a shard that is too long to commit whole.
func (w *minioShapeBuffer) shard(shard []byte) {
	if shard == nil {
		w.u8(minioTagNil)
		return
	}
	if len(shard) <= minioShapeInlineLimit {
		w.u8(minioTagInline)
		w.u32(len(shard))
		w.bytes(shard)
		return
	}
	w.u8(minioTagDigest)
	w.bytes(minioShapeDigest(shard))
}
