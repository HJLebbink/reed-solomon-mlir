package reedsolomon

import (
	"bytes"
	"crypto/sha256"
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
var vectorMagic = []byte("RSVEC001")

// inlineLimit is the largest shard the file stores as bytes.
const inlineLimit = 512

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
	log          [fieldSize]byte
	exp          [fieldSize]byte
	inv          [fieldSize]byte
	mul          [fieldSize][fieldSize]byte
	sample       []byte
	sampleDigest []byte
	records      []vecRecord
}

// parseVectors reads the whole file and reports the offset it stopped at, so that a truncated or
// a damaged file never looks like a coding mistake.
func parseVectors(data []byte) (*vectors, error) {
	c := &recordCursor{name: "vector file", data: data}
	c.literal(string(vectorMagic))
	v := &vectors{}
	for !c.done() {
		switch tag := c.u8(); tag {
		case recordTable:
			kind := c.u8()
			n := c.u32()
			b := c.take(n)
			if c.err != nil {
				break
			}
			switch kind {
			case tableLog, tableExp, tableInv:
				if n != fieldSize {
					c.failf("table %d holds %d bytes", kind, n)
					break
				}
				// The three kinds are numbered in the order of this list.
				tables := [...]*[fieldSize]byte{&v.log, &v.exp, &v.inv}
				copy(tables[kind][:], b)
			case tableMul:
				if n != fieldSize*fieldSize {
					c.failf("the multiply table holds %d bytes", n)
					break
				}
				for row := range v.mul {
					copy(v.mul[row][:], b[row*fieldSize:])
				}
			default:
				c.failf("unknown table kind %d", kind)
			}
		case recordDigestSample:
			v.sample = c.take(c.u32())
			v.sampleDigest = c.take(32)
		case recordEncode, recordReconstruct:
			v.records = append(v.records, vecReadRecord(c, tag))
		default:
			c.failf("offset %d: unknown record tag %d", c.pos-1, tag)
		}
	}
	return v, c.err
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
		rec.shards = append(rec.shards, vecReadShard(c))
	}
	return rec
}

// vecReadShard reads one shard value of a record.
func vecReadShard(c *recordCursor) recordBytes {
	switch tag := c.u8(); tag {
	case 0:
		n := c.u32()
		if n > inlineLimit {
			c.failf("offset %d: a shard of %d bytes is stored as bytes, above the limit of %d", c.pos, n, inlineLimit)
		}
		return recordBytes{bytes: c.take(n)}
	case 1:
		return recordBytes{digest: true, bytes: c.take(32)}
	default:
		c.failf("offset %d: unknown shard tag %d", c.pos, tag)
		return recordBytes{}
	}
}

// readVectors loads and parses the file, and skips the test when a lone module copy does not hold
// the file beside it.
func readVectors(t *testing.T) *vectors {
	t.Helper()
	v, err := parseVectors(readRecordFile(t, vectorFile, true))
	if err != nil {
		t.Fatalf("%s is not a vector file (%v)", vectorFile, err)
	}
	return v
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
	if v.log != logTable {
		t.Errorf("the log table differs")
	}
	if v.exp != expTable {
		t.Errorf("the exp table differs")
	}
	if v.inv != invTable {
		t.Errorf("the inverse table differs")
	}
	if v.mul != mulTable {
		t.Errorf("the multiply table differs")
	}
}

func TestDigestImplementationMatchesTheGoCodec(t *testing.T) {
	v := readVectors(t)
	if v.sample == nil {
		t.Fatal("the file holds no digest sample")
	}
	// The digest implementation has to agree with the one that wrote the file, or a digest of a
	// big shard would prove nothing.
	sum := sha256.Sum256(v.sample)
	if !bytes.Equal(sum[:], v.sampleDigest) {
		t.Errorf("this sha256 disagrees with the one that wrote the file")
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

// dataShardsOf fills the data shards of a record with the generator, one independent stream per
// shard. The Go test that wrote the file runs the same arithmetic on the same coordinates, so both
// languages fill a shard the same way.
func dataShardsOf(h vecHeader) [][]byte {
	out := make([][]byte, h.data)
	for s := range out {
		target := make([]byte, h.size)
		r := &splitmix{state: seedOf(h, s)}
		r.fill(target)
		out[s] = target
	}
	return out
}

// seedOf is the 16 label bytes of one shard of one record folded into a seed. The label holds the
// tag of the record type, the shape, the shard size, the matrix kind, the case number and the shard
// index.
func seedOf(h vecHeader, shard int) uint64 {
	var label [16]byte
	label[0] = recordEncode
	binary.LittleEndian.PutUint16(label[1:3], uint16(h.data))
	binary.LittleEndian.PutUint16(label[3:5], uint16(h.parity))
	binary.LittleEndian.PutUint32(label[5:9], uint32(h.size))
	label[9] = h.matrix
	binary.LittleEndian.PutUint32(label[10:14], h.caseNo)
	binary.LittleEndian.PutUint16(label[14:16], uint16(shard))
	return fnv1a(string(label[:]))
}

// splitmix is splitmix64, the generator that fills the input shards of a record.
type splitmix struct {
	state uint64
}

func (r *splitmix) next() uint64 {
	r.state += 0x9E3779B97F4A7C15
	z := r.state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

// fill writes the drawn bytes over target, eight bytes per draw, from the low byte up.
func (r *splitmix) fill(target []byte) {
	i := 0
	for i < len(target) {
		word := r.next()
		for k := 0; k < 8; k++ {
			if i == len(target) {
				break
			}
			target[i] = byte(word >> (8 * k))
			i++
		}
	}
}
