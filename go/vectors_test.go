package reedsolomon

import (
	"encoding/binary"
	"flag"
	"fmt"
	"testing"
)

// The vectors that the Rust crate and this package compare themselves with. A run inside a copy
// of upstream writes them; see docs/testing.md.

// rsVectorsOut is the path of the vector file that such a run writes.
var rsVectorsOut = flag.String("rs-vectors", "", "the path of the vector file to write")

// rsVectorMagic starts the file, so a reader can tell a vector file from any other file.
const rsVectorMagic = "RSVEC001"

// rsEncodeSizes are the shard sizes of the encode records, in bytes.
var rsEncodeSizes = []int{1, 63, 64, 4096, 100003}

// rsReconstructSizes are the shard sizes of the reconstruct records. The 5x3 shape, which the
// vectors cover with every small lost set, gets the two sizes.
var (
	rsReconstructSizes      = []int{4096}
	rsReconstructSizesSmall = []int{64, 4096}
)

// The record tags of the file. A record starts with its tag.
const (
	rsRecordTable        byte = 1
	rsRecordEncode       byte = 2
	rsRecordReconstruct  byte = 3
	rsRecordDigestSample byte = 4
)

// The table kinds of a table record.
const (
	rsTableLog byte = iota
	rsTableExp
	rsTableInv
	rsTableMul
)

// The matrix kinds a record names, which decide the coding matrix the encoder was built with.
const (
	rsMatrixDefault byte = iota
	rsMatrixCauchy
)

// TestRSVectors compares the field tables, the parity of every shape and the shards of every rebuild with those of
// upstream. A record carries the shape, the shard size, the matrix kind and a case number, which are also the seed of the
// generator that fills the input shards.
func TestRSVectors(t *testing.T) {
	w := &rsWriter{}
	w.bytes([]byte(rsVectorMagic))
	w.tables()
	w.digestSample()
	w.encodeRecords()
	w.reconstructRecords()
	w.finish(t, *rsVectorsOut, "../rust/reedsolomon/testdata/vectors.bin")
}

type rsWriter struct{ recordWriter }

// header writes the fields that name a record. They are also the seed of the input generator, so a
// reader rebuilds the input shards from them.
func (w *rsWriter) header(tag byte, data, parity, size int, cauchy bool, caseIdx int) {
	kind := rsMatrixDefault
	if cauchy {
		kind = rsMatrixCauchy
	}
	w.begin(fmt.Sprintf("tag %d, %dx%d of %d bytes, matrix %d, case %d", tag, data, parity, size, kind, caseIdx))
	w.u8(tag)
	w.u16(data)
	w.u16(parity)
	w.u32(size)
	w.u8(kind)
	w.u32(caseIdx)
}

// tables writes the field tables of the package, so that the Rust codec can compare the tables it
// generates against the ones this package multiplies with.
func (w *rsWriter) tables() {
	for _, kind := range []byte{rsTableLog, rsTableExp, rsTableInv} {
		var table *[256]byte
		switch kind {
		case rsTableLog:
			table = &logTable
		case rsTableExp:
			table = &expTable
		case rsTableInv:
			table = &invTable
		}
		w.u8(rsRecordTable)
		w.u8(kind)
		w.u32(len(table))
		w.bytes(table[:])
	}
	w.u8(rsRecordTable)
	w.u8(rsTableMul)
	w.u32(len(mulTable) * len(mulTable[0]))
	for _, row := range mulTable {
		w.bytes(row[:])
	}
}

// digestSample writes the digest of a fixed payload, so that the reader can check its own digest
// implementation against this package's before it trusts a single digest of the file.
func (w *rsWriter) digestSample() {
	payload := []byte("rs-vectors-digest-sample")
	w.u8(rsRecordDigestSample)
	w.u32(len(payload))
	w.bytes(payload)
	w.bytes(recordDigest(payload))
}

// rsShapes returns the shapes of the records: 1 to 12 data shards with 1 to 10 parity shards, and
// 17x3, which stands outside the range.
func rsShapes() [][2]int {
	shapes := make([][2]int, 0, 121)
	for data := 1; data <= 12; data++ {
		for parity := 1; parity <= 10; parity++ {
			shapes = append(shapes, [2]int{data, parity})
		}
	}
	return append(shapes, [2]int{17, 3})
}

// encodeRecords writes one record per shape, shard size and matrix kind: the input shards the
// generator fills, and the parity shards the package computes for them.
func (w *rsWriter) encodeRecords() {
	for _, cauchy := range []bool{false, true} {
		for _, shape := range rsShapes() {
			for _, size := range rsEncodeSizes {
				data, parity := shape[0], shape[1]
				inputs := rsInputs(data, parity, size, cauchy, 0)
				enc := rsNew(data, parity, cauchy)
				shards := make([][]byte, data+parity)
				copy(shards, inputs)
				for i := data; i < len(shards); i++ {
					shards[i] = make([]byte, size)
				}
				if err := enc.Encode(shards); err != nil {
					panic(fmt.Sprintf("encode %dx%d size %d: %v", data, parity, size, err))
				}
				w.header(rsRecordEncode, data, parity, size, cauchy, 0)
				for _, shard := range shards[data:] {
					w.blob(shard)
				}
			}
		}
	}
}

// reconstructRecords writes one record per lost shard set: the set, and every shard of the block
// after the package has reconstructed it.
func (w *rsWriter) reconstructRecords() {
	for _, cauchy := range []bool{false, true} {
		for _, shape := range rsShapes() {
			data, parity := shape[0], shape[1]
			sizes := rsReconstructSizes
			if data == 5 && parity == 3 {
				sizes = rsReconstructSizesSmall
			}
			for _, size := range sizes {
				sets := rsLostSets(data, parity, size, cauchy)
				for caseIdx, lost := range sets {
					w.reconstructCase(data, parity, size, cauchy, caseIdx, lost)
				}
			}
		}
	}
}

// reconstructCase writes the record of one lost shard set. The block starts complete: the generator
// fills the data shards and the package computes the parity shards. The test then drops the lost
// shards and reconstructs them, and the record stores the whole block.
func (w *rsWriter) reconstructCase(data, parity, size int, cauchy bool, caseIdx int, lost []int) {
	block := rsBlock(data, parity, size, cauchy, caseIdx)
	shards := make([][]byte, len(block))
	copy(shards, block)
	for _, idx := range lost {
		shards[idx] = nil
	}
	enc := rsNew(data, parity, cauchy)
	if err := enc.Reconstruct(shards); err != nil {
		panic(fmt.Sprintf("reconstruct %dx%d size %d lost %v: %v", data, parity, size, lost, err))
	}
	w.header(rsRecordReconstruct, data, parity, size, cauchy, caseIdx)
	w.u16(len(lost))
	for _, idx := range lost {
		w.u16(idx)
	}
	for _, shard := range shards {
		w.blob(shard)
	}
}

// rsLostSets returns the lost shard sets of a shape. The 5x3 shape gets every set of size 1 and 2,
// in the order of the indices. Every other shape gets 10 sets that the generator draws, each with
// between 1 and parity shards lost, which is the most the shape can recover.
func rsLostSets(data, parity, size int, cauchy bool) [][]int {
	total := data + parity
	if data == 5 && parity == 3 {
		sets := make([][]int, 0, total+total*(total-1)/2)
		for i := range total {
			sets = append(sets, []int{i})
		}
		for i := range total {
			for j := i + 1; j < total; j++ {
				sets = append(sets, []int{i, j})
			}
		}
		return sets
	}
	kind := rsMatrixDefault
	if cauchy {
		kind = rsMatrixCauchy
	}
	seed := rsSeed(rsRecordReconstruct, data, parity, size, kind, 0, 0)
	r := &splitmix{state: seed}
	sets := make([][]int, 0, 10)
	for range 10 {
		lost := r.distinct(1+int(r.next()%uint64(parity)), total)
		sets = append(sets, lost)
	}
	return sets
}

// rsNew builds the encoder of a shape with the matrix kind of the record. A shape that cannot be
// built panics, which fails the test that asked for the file.
func rsNew(data, parity int, cauchy bool) Encoder {
	var opts []Option
	if cauchy {
		opts = append(opts, WithCauchyMatrix())
	}
	enc, err := New(data, parity, opts...)
	if err != nil {
		panic(fmt.Sprintf("new %dx%d: %v", data, parity, err))
	}
	return enc
}

// rsBlock returns the complete block of a record: the generated data shards and the parity shards
// the package computes for them.
func rsBlock(data, parity, size int, cauchy bool, caseIdx int) [][]byte {
	shards := rsInputs(data, parity, size, cauchy, caseIdx)
	for i := data; i < len(shards); i++ {
		shards[i] = make([]byte, size)
	}
	if err := rsNew(data, parity, cauchy).Encode(shards); err != nil {
		panic(fmt.Sprintf("encode %dx%d size %d: %v", data, parity, size, err))
	}
	return shards
}

// rsInputs fills the data shards of a record with the generator, one independent stream per shard.
func rsInputs(data, parity, size int, cauchy bool, caseIdx int) [][]byte {
	kind := rsMatrixDefault
	if cauchy {
		kind = rsMatrixCauchy
	}
	shards := make([][]byte, data+parity)
	for i := range data {
		shards[i] = make([]byte, size)
		seed := rsSeed(rsRecordEncode, data, parity, size, kind, caseIdx, i)
		(&splitmix{state: seed}).fill(shards[i])
	}
	return shards
}

// rsSeed folds the coordinates of one shard of one record into the seed of its generator. The Rust
// codec runs the same arithmetic on the same bytes, so both languages fill a shard the same way.
// The 16 label bytes hold the tag, the data shard count, the parity shard count, the shard size,
// the matrix kind, the case number and the shard index.
func rsSeed(tag byte, data, parity, size int, kind byte, caseIdx, shardIdx int) uint64 {
	var label [16]byte
	label[0] = tag
	binary.LittleEndian.PutUint16(label[1:3], uint16(data))
	binary.LittleEndian.PutUint16(label[3:5], uint16(parity))
	binary.LittleEndian.PutUint32(label[5:9], uint32(size))
	label[9] = kind
	binary.LittleEndian.PutUint32(label[10:14], uint32(caseIdx))
	binary.LittleEndian.PutUint16(label[14:16], uint16(shardIdx))
	return recordSeed(label[:])
}
