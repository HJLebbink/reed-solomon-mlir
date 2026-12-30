package reedsolomon

import (
	"bytes"
	"slices"
	"testing"
)

// leo8New builds the codec that the records call.
func leo8New(data, parity int) (Encoder, error) {
	enc, err := newLeopardFF8(data, parity, nil, 0)
	if err != nil {
		return nil, err
	}
	leo8ApplyForcedSet(enc)
	return enc, nil
}

// leo8FieldTables are the field tables in the order of their kinds in the record file.
func leo8FieldTables() [][]byte {
	leopard8InitConstants()
	return [][]byte{
		leo8Bytes(leopard8Exp[:]), leo8Bytes(leopard8Log[:]), leo8Bytes(leopard8Skew[:]),
		leo8Bytes(leopard8LogWalsh[:]), bytes.Join(rowsOf(leopard8Products[:]), nil),
	}
}

// rowsOf views the rows of a table as slices.
func rowsOf(table [][256]byte) [][]byte {
	rows := make([][]byte, len(table))
	for i := range table {
		rows[i] = table[i][:]
	}
	return rows
}

// leo8Codec builds the codec of a shape, with the set of kernels a check forced upon the codecs of this
// family where a check forced one. It fails the test or the benchmark when the shape refuses to build.
func leo8Codec(t testing.TB, data, parity int) *leopardFF8 {
	t.Helper()
	enc, err := newLeopardFF8(data, parity, nil, 0)
	if err != nil {
		t.Fatalf("a codec of %dx%d refused to build: %v", data, parity, err)
	}
	leo8ApplyForcedSet(enc)
	return enc
}

// leo8Block returns the complete block of a record: the generated data shards and the parity shards
// this codec codes for them.
func leo8Block(t testing.TB, enc *leopardFF8, data, parity, size, caseIdx int) [][]byte {
	t.Helper()
	shards := make([][]byte, data+parity)
	for i := range data {
		shards[i] = leo8Input(leo8RecordEncode, data, parity, size, caseIdx, i)
	}
	for i := data; i < len(shards); i++ {
		shards[i] = make([]byte, size)
	}
	if err := enc.Encode(shards); err != nil {
		t.Fatalf("encode of the block of %dx%d size %d: %v", data, parity, size, err)
	}
	return shards
}

// TestLeopard8VerifyCoversEveryRange guards that Verify checks a block of more than one range of
// leo8Chunk bytes. Verify accepts the intact block and rejects a block with one byte changed in any
// range.
func TestLeopard8VerifyCoversEveryRange(t *testing.T) {
	const data, parity = 8, 4
	enc := leo8Codec(t, data, parity)
	for _, size := range []int{leo8Chunk + leo8Unit, 2 * leo8Chunk, 3*leo8Chunk + 5*leo8Unit} {
		shards := leo8Block(t, enc, data, parity, size, 0)
		if ok, err := enc.Verify(shards); !ok || err != nil {
			t.Fatalf("size %d: Verify of the intact block answers %v, %v", size, ok, err)
		}
		for _, at := range []int{0, leo8Chunk, size - 1} {
			last := shards[data+parity-1]
			last[at] ^= 1
			if ok, err := enc.Verify(shards); ok || err != nil {
				t.Errorf("size %d: Verify with parity byte %d changed answers %v, %v", size, at, ok, err)
			}
			last[at] ^= 1
		}
	}
}

// leo8PaddingShapes are shapes whose data shards fill the groups of a transform and shapes whose last group
// is short.
var leo8PaddingShapes = [][2]int{{32, 32}, {100, 16}, {3, 5}, {5, 5}, {7, 9}, {12, 4}, {17, 33}, {1, 2}, {2, 3}, {64, 64}}

// TestLeo8GroupClearCoversThePaddingTheTransformReads guards the clear of [leo8Work.code]. The clear
// covers exactly the positions the inverse transform of a group reads before writing them. The clear
// therefore reaches every position that needs zeros and no position a later write fills.
func TestLeo8GroupClearCoversThePaddingTheTransformReads(t *testing.T) {
	for _, shape := range leo8PaddingShapes {
		enc := leo8Codec(t, shape[0], shape[1])
		data := make([][]byte, shape[0])
		for i := range data {
			data[i] = leo8Input(leo8RecordEncode, shape[0], shape[1], leo8Unit, 0, i)
		}
		for g := range enc.groups {
			count := enc.groupCount(g)
			clean := leo8ProbeGroup(enc, data, g, count, -1, 0)
			var read []int
			for position := range enc.m {
				if !slices.EqualFunc(leo8ProbeGroup(enc, data, g, count, position, 0xA5), clean, bytes.Equal) {
					read = append(read, position)
				}
			}
			var cleared []int
			for i := leo8ClearStart(count, enc.m); i < enc.m; i++ {
				cleared = append(cleared, i)
			}
			if !slices.Equal(read, cleared) {
				t.Errorf("%dx%d group %d of %d: the transform reads %v and the call clears %v",
					shape[0], shape[1], g, enc.groups, read, cleared)
			}
		}
	}
}

// leo8ProbeGroup runs the inverse transform of one group of a shape over fresh buffers, with the buffer
// of one position filled with a byte no clean run leaves behind. The group of a coding call differs from
// these buffers in that one position alone.
func leo8ProbeGroup(enc *leopardFF8, data [][]byte, g, count, position int, dirt byte) [][]byte {
	m := enc.m
	zeros := make([]byte, leo8Unit)
	buf := make([][]byte, m)
	for i := range buf {
		b := make([]byte, leo8Unit)
		if i == position {
			for j := range b {
				b[j] = dirt
			}
		}
		buf[i] = b
	}
	sources := make([][]byte, m)
	for i := range count {
		sources[i] = data[g*m+i][:leo8Unit]
	}
	for i := count; i < m; i++ {
		sources[i] = zeros
	}
	leo8Inverse(enc.kernels, enc.xors, buf, sources, m, count, (g+1)*m-1)
	return buf
}

// TestLeo8EncodeIgnoresTheParityShards guards what lets [leo8Work.code] transform the first group into
// the scratch of the call. Every scratch position is written before the call reads the position, and
// the same holds for every parity buffer. No byte left in a parity shard by the caller reaches the
// parity the call answers with.
func TestLeo8EncodeIgnoresTheParityShards(t *testing.T) {
	const length = 4 * leo8Unit
	for _, shape := range leo8PaddingShapes {
		enc := leo8Codec(t, shape[0], shape[1])
		shards := leo8Block(t, enc, shape[0], shape[1], length, 0)
		want := cloneShards(shards)
		for _, shard := range shards[shape[0]:] {
			writeOver(shard, 0x5A)
		}
		if err := enc.Encode(shards); err != nil {
			t.Fatalf("encode of %dx%d from dirty parity: %v", shape[0], shape[1], err)
		}
		for i := range want {
			if !bytes.Equal(want[i], shards[i]) {
				t.Errorf("%dx%d: shard %d depends on the bytes the caller left in the parity", shape[0], shape[1], i)
			}
		}
	}
}
