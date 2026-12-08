package reedsolomon

import (
	"crypto/sha256"
	"encoding/binary"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

// rsVectorsOut is the path of the vector file to write. A plain go test leaves it empty and skips
// the test, so a normal run never rewrites a file. The Rust codec of the kernels repository reads
// the file. cargo xtask vectors copies this file into a writable copy of the package, runs the
// test there, and names that file with -args -rs-vectors=<path>.
var rsVectorsOut = flag.String("rs-vectors", "", "the path of the vector file for the Rust codec to write")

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

// rsInlineLimit is the largest shard the file stores as bytes. It stores a larger shard as its
// SHA-256 digest, which keeps the committed file small next to the bytes of the big shard sizes.
const rsInlineLimit = 512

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

// TestWriteRSVectors writes the vectors the Rust codec compares itself against, so that the two
// codecs encode and reconstruct the same bytes with the same matrices. It writes the file named by
// the flag -rs-vectors, and only when that flag holds a path.
//
// A record carries the shape, the shard size, the matrix kind and a case number. Those fields are
// also the seed of the generator that fills the input shards, which the Rust codec repeats, so the
// file carries only the expected output of every record.
func TestWriteRSVectors(t *testing.T) {
	if *rsVectorsOut == "" {
		t.Skip("pass -args -rs-vectors=<path> to write the vector file")
	}
	path := filepath.FromSlash(*rsVectorsOut)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	w := &rsWriter{}
	w.bytes([]byte(rsVectorMagic))
	w.tables()
	w.digestSample()
	w.encodeRecords()
	w.reconstructRecords()

	if _, err := f.Write(w.buf); err != nil {
		t.Fatal(err)
	}
	t.Logf("wrote %s: %d bytes, %d records", path, len(w.buf), w.records)
}

// rsWriter builds the file in memory and counts the records it holds.
type rsWriter struct {
	buf     []byte
	records int
}

func (w *rsWriter) u8(v byte)      { w.buf = append(w.buf, v) }
func (w *rsWriter) u16(v int)      { w.buf = binary.LittleEndian.AppendUint16(w.buf, uint16(v)) }
func (w *rsWriter) u32(v int)      { w.buf = binary.LittleEndian.AppendUint32(w.buf, uint32(v)) }
func (w *rsWriter) bytes(p []byte) { w.buf = append(w.buf, p...) }

// shard writes the expected value of one shard: its bytes when it is small enough, and its
// SHA-256 digest otherwise.
func (w *rsWriter) shard(sh []byte) {
	if len(sh) <= rsInlineLimit {
		w.u8(0)
		w.u32(len(sh))
		w.bytes(sh)
		return
	}
	sum := sha256.Sum256(sh)
	w.u8(1)
	w.bytes(sum[:])
}

// header writes the fields that name a record. They are also the seed of the input generator, so a
// reader rebuilds the input shards from them.
func (w *rsWriter) header(tag byte, data, parity, size int, cauchy bool, caseIdx int) {
	kind := rsMatrixDefault
	if cauchy {
		kind = rsMatrixCauchy
	}
	w.u8(tag)
	w.u16(data)
	w.u16(parity)
	w.u32(size)
	w.u8(kind)
	w.u32(caseIdx)
	w.records++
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
	sum := sha256.Sum256(payload)
	w.u8(rsRecordDigestSample)
	w.u32(len(payload))
	w.bytes(payload)
	w.bytes(sum[:])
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
					w.shard(shard)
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
	for i := range shards {
		if len(shards[i]) != size {
			panic(fmt.Sprintf("reconstruct %dx%d size %d lost %v: shard %d has len %d", data, parity, size, lost, i, len(shards[i])))
		}
		for j := range shards[i] {
			if shards[i][j] != block[i][j] {
				panic(fmt.Sprintf("reconstruct %dx%d size %d lost %v: shard %d byte %d differs", data, parity, size, lost, i, j))
			}
		}
	}
	w.header(rsRecordReconstruct, data, parity, size, cauchy, caseIdx)
	w.u16(len(lost))
	for _, idx := range lost {
		w.u16(idx)
	}
	for _, shard := range shards {
		w.shard(shard)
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
	r := &rsRand{state: seed}
	sets := make([][]int, 0, 10)
	for range 10 {
		count := 1 + int(r.next()%uint64(parity))
		lost := make([]int, 0, count)
		for len(lost) < count {
			candidate := int(r.next() % uint64(total))
			if !contains(lost, candidate) {
				lost = append(lost, candidate)
			}
		}
		sets = append(sets, lost)
	}
	return sets
}

func contains(set []int, v int) bool {
	for _, e := range set {
		if e == v {
			return true
		}
	}
	return false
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
		(&rsRand{state: seed}).fill(shards[i])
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
	const offset, prime = uint64(0xcbf29ce484222325), uint64(0x100000001b3)
	h := offset
	for _, b := range label {
		h ^= uint64(b)
		h *= prime
	}
	return h
}

// rsRand is splitmix64, the generator that fills the input shards. It draws 64-bit words, and
// rsRand.fill takes the bytes of a word from the low byte up.
type rsRand struct{ state uint64 }

func (r *rsRand) next() uint64 {
	r.state += 0x9E3779B97F4A7C15
	z := r.state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

func (r *rsRand) fill(p []byte) {
	for i := 0; i < len(p); {
		v := r.next()
		for k := 0; k < 8 && i < len(p); k++ {
			p[i] = byte(v >> (8 * k))
			i++
		}
	}
}
