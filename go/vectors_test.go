package reedsolomon

import (
	"encoding/binary"
	"testing"
)

// Compares the codec against the vectors upstream wrote.
//
// testdata/vectors.bin of the Rust crate holds the field tables of the Go codec. It also holds the
// parity shards the codec computes for every shape, shard size and matrix kind, and the block the
// codec reconstructs for every lost shard set. This test rebuilds each case here and compares the
// bytes: a shard of a record holds its bytes, or its SHA-256 digest when the shard is too big to
// commit.
//
// The file lies beside the module in the repository. A copy of the module that travels alone does
// not carry it. The test skips there and runs where the file is present.

// vectorFile is the Rust crate's vector file, relative to this directory.
const vectorFile = "../rust/reedsolomon/testdata/vectors.bin"

// vectorMagic is the byte sequence that starts the file.
const vectorMagic = "RSVEC001"

// The record tags and the table kinds of the file.
const (
	recordTable        = 1
	recordEncode       = 2
	recordReconstruct  = 3
	recordDigestSample = 4
	tableLog           = 0
	tableExp           = 1
	tableInv           = 2
	tableMul           = 3
	matrixDefault      = 0
	matrixCauchy       = 1
)

// vecHeader is the shape, size and matrix kind of a record, which is also the seed of its input
// generator.
type vecHeader struct {
	tag    byte
	data   int
	parity int
	size   int
	matrix byte
	caseNo uint32
}

// vecRecord is one record of the file.
type vecRecord struct {
	header vecHeader
	// lost holds the lost shard indices of a reconstruct record.
	lost []int
	// shards holds the expected shards: the parity shards of an encode record, the whole block
	// of a reconstruct record.
	shards []recordBytes
}

// vectors is the content of the file.
type vectors struct {
	tables  map[byte]string
	records []vecRecord
}

// readVectors loads and parses the file, and skips the test when a lone module copy does not hold
// the file beside it.
func readVectors(t *testing.T) *vectors {
	t.Helper()
	c := openRecordFile(t, vectorFile, vectorMagic, true)
	v := &vectors{tables: map[byte]string{}}
	for !c.done() {
		switch tag := c.u8(); tag {
		case recordTable:
			kind := c.u8()
			v.tables[kind] = string(c.take(c.u32()))
		case recordDigestSample: // a text and its digest, which name the digest of the format
			c.take(c.u32())
			c.digest()
		case recordEncode, recordReconstruct:
			v.records = append(v.records, vecReadRecord(c, tag))
		default:
			c.failf("offset %d: unknown record tag %d", c.pos-1, tag)
		}
	}
	c.finish(t)
	return v
}

// vecReadRecord reads one encode or reconstruct record, with its lost set and its expected shards.
func vecReadRecord(c *recordCursor, tag byte) vecRecord {
	var rec vecRecord
	h := &rec.header
	h.tag = tag
	h.data = c.u16()
	h.parity = c.u16()
	h.size = c.u32()
	h.matrix = c.u8()
	h.caseNo = uint32(c.u32())
	count := h.parity
	if tag == recordReconstruct {
		for range c.u16() {
			rec.lost = append(rec.lost, c.u16())
		}
		count = h.data + h.parity
	}
	for range count {
		rec.shards = append(rec.shards, c.blob())
	}
	return rec
}

// newFor builds the encoder of a record's shape and matrix kind.
func newFor(t *testing.T, h vecHeader) Encoder {
	t.Helper()
	var opts []Option
	if h.matrix == matrixCauchy {
		opts = append(opts, WithCauchyMatrix())
	}
	return mustNew(t, h.data, h.parity, opts...)
}

func TestFieldTablesMatchTheGoCodec(t *testing.T) {
	v := readVectors(t)
	var mul []byte
	for row := range mulTable {
		mul = append(mul, mulTable[row][:]...)
	}
	for kind, have := range map[byte][]byte{
		tableLog: logTable[:], tableExp: expTable[:], tableInv: invTable[:], tableMul: mul,
	} {
		if v.tables[kind] != string(have) {
			t.Errorf("table %d differs from the one of the file", kind)
		}
	}
}

func TestEncodeMatchesTheGoCodec(t *testing.T) {
	v := readVectors(t)
	checked := 0
	for _, rec := range v.records {
		if rec.header.tag != recordEncode {
			continue
		}
		h := rec.header
		rs := newFor(t, h)
		shards := dataShardsOf(h)
		for p := 0; p < h.parity; p++ {
			shards = append(shards, make([]byte, h.size))
		}
		if err := rs.Encode(shards); err != nil {
			t.Fatalf("encode %dx%d size %d: %v", h.data, h.parity, h.size, err)
		}
		for index, want := range rec.shards {
			got := shards[h.data+index]
			if !want.matches(got) {
				t.Fatalf("parity shard %d of %dx%d size %d case %d matrix %d differs\n  want %s\n  got  %s",
					index, h.data, h.parity, h.size, h.caseNo, h.matrix, want.preview(), recordPreview(got))
			}
		}
		checked++
	}
	if checked <= 1000 {
		t.Fatalf("only %d encode records in the file", checked)
	}
	t.Logf("encode: %d records compared", checked)
}

func TestReconstructMatchesTheGoCodec(t *testing.T) {
	v := readVectors(t)
	checked := 0
	for _, rec := range v.records {
		if rec.header.tag != recordReconstruct {
			continue
		}
		h := rec.header
		rs := newFor(t, h)
		total := h.data + h.parity
		if len(rec.shards) != total {
			t.Fatalf("the record holds %d shards, the shape has %d", len(rec.shards), total)
		}
		shards := dataShardsOf(h)
		parity := make([][]byte, h.parity)
		for p := range parity {
			parity[p] = make([]byte, h.size)
		}
		all := make([][]byte, 0, total)
		all = append(all, shards...)
		all = append(all, parity...)
		if err := rs.Encode(all); err != nil {
			t.Fatalf("encode of the block of %dx%d size %d: %v", h.data, h.parity, h.size, err)
		}
		shards = append(shards, parity...)
		for _, index := range rec.lost {
			shards[index] = nil
		}
		if err := rs.Reconstruct(shards); err != nil {
			t.Fatalf("reconstruct %dx%d size %d case %d lost %v: %v", h.data, h.parity, h.size, h.caseNo, rec.lost, err)
		}
		for index, want := range rec.shards {
			got := shards[index]
			if got == nil {
				t.Fatalf("shard %d stayed missing after a reconstruct of %v", index, rec.lost)
			}
			if len(got) != h.size {
				t.Fatalf("shard %d has the wrong length", index)
			}
			if !want.matches(got) {
				t.Fatalf("shard %d of %dx%d size %d case %d lost %v differs", index, h.data, h.parity, h.size, h.caseNo, rec.lost)
			}
		}
		checked++
	}
	if checked <= 1000 {
		t.Fatalf("only %d reconstruct records in the file", checked)
	}
	t.Logf("reconstruct: %d records compared", checked)
}

// dataShardsOf draws the data shards of a record, one independent stream per shard.
func dataShardsOf(h vecHeader) [][]byte {
	out := make([][]byte, h.data)
	for s := range out {
		out[s] = drawBytes(seedOf(h, s), h.size)
	}
	return out
}

// seedOf is the seed of one shard of one record. The label holds the tag of the record type, the shape,
// the shard size, the matrix kind, the case number and the shard index.
func seedOf(h vecHeader, shard int) uint64 {
	var label [16]byte
	label[0] = recordEncode
	binary.LittleEndian.PutUint16(label[1:3], uint16(h.data))
	binary.LittleEndian.PutUint16(label[3:5], uint16(h.parity))
	binary.LittleEndian.PutUint32(label[5:9], uint32(h.size))
	label[9] = h.matrix
	binary.LittleEndian.PutUint32(label[10:14], h.caseNo)
	binary.LittleEndian.PutUint16(label[14:16], uint16(shard))
	return recordSeed(label[:])
}
