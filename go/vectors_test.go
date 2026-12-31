package reedsolomon

import (
	"encoding/binary"
	"flag"
	"fmt"
	"testing"
)

// The record of the Rust crate: the tables of GF(2^8), encodes and rebuilds. This test and those of the crate compare
// themselves with the same file. docs/testing.md describes how to write it.

var rsVectorsOut = flag.String("rs-vectors", "", "the path of the vector file to write")

const rsVectorMagic = "RSVEC001"

var rsEncodeSizes = []int{1, 63, 64, 4096, 100003}

// The shape 5x3 gets a record for every loss of one or two shards.
var (
	rsReconstructSizes      = []int{4096}
	rsReconstructSizesSmall = []int{64, 4096}
)

const (
	rsRecordTable        byte = 1
	rsRecordEncode       byte = 2
	rsRecordReconstruct  byte = 3
	rsRecordDigestSample byte = 4
)

const (
	rsTableLog byte = iota
	rsTableExp
	rsTableInv
	rsTableMul
)

const (
	rsMatrixDefault byte = iota
	rsMatrixCauchy
)

// TestRSVectors writes the whole file again in memory and compares it with the committed one.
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

// header names the call. Its fields also fix the random input, so the file holds no input.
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

// tables lets the crate compare its own tables entry by entry.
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

// digestSample lets a reader check that it computes the same kind of digest.
func (w *rsWriter) digestSample() {
	payload := []byte("rs-vectors-digest-sample")
	w.u8(rsRecordDigestSample)
	w.u32(len(payload))
	w.bytes(payload)
	w.bytes(recordDigest(payload))
}

// rsShapes includes 17x3, which is wider than one kernel call.
func rsShapes() [][2]int {
	shapes := make([][2]int, 0, 121)
	for data := 1; data <= 12; data++ {
		for parity := 1; parity <= 10; parity++ {
			shapes = append(shapes, [2]int{data, parity})
		}
	}
	return append(shapes, [2]int{17, 3})
}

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

// reconstructCase records the whole block after the rebuild, which also shows a call that changes another shard.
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

// rsLostSets returns every loss of one or two shards for 5x3, and ten random losses for the other shapes.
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

// rsSeed names the random bytes of one shard. The crate computes the same seed, so the order of the fields is part of
// the format.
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
