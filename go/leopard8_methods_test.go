package reedsolomon

import "testing"

// TestLeopard8UnsupportedMethodsIgnoreTheirInput covers the three methods the codec cannot do. The
// three methods answer [ErrNotSupported] without looking at what they were handed. A call with a shard
// list of another length than the shape has therefore gets the same answer as a call with the right
// list.
func TestLeopard8UnsupportedMethodsIgnoreTheirInput(t *testing.T) {
	enc := leo8Codec(t, 5, 3)
	wrong := make([][]byte, 2)
	short := make([][]byte, 3)
	calls := []struct {
		name string
		err  error
	}{
		{"EncodeIdx", enc.EncodeIdx(nil, -1, wrong)},
		{"Update", enc.Update(wrong, short)},
		{"DecodeIdx", enc.DecodeIdx(short, nil, wrong)},
	}
	for _, call := range calls {
		if call.err != ErrNotSupported {
			t.Errorf("%s of a wrong shard list: got %v, want %v", call.name, call.err, ErrNotSupported)
		}
	}
}

// TestLeopard8ShapeOfTheCodec checks that the codec reports the shape it was built with and the shard
// size the transforms work in.
func TestLeopard8ShapeOfTheCodec(t *testing.T) {
	const data, parity = 7, 4
	enc := leo8Codec(t, data, parity)
	if got := enc.DataShards(); got != data {
		t.Errorf("DataShards: %d, want %d", got, data)
	}
	if got := enc.ParityShards(); got != parity {
		t.Errorf("ParityShards: %d, want %d", got, parity)
	}
	if got := enc.TotalShards(); got != data+parity {
		t.Errorf("TotalShards: %d, want %d", got, data+parity)
	}
	if got := enc.ShardSizeMultiple(); got != leo8Unit {
		t.Errorf("ShardSizeMultiple: %d, want %d", got, leo8Unit)
	}
	shards := enc.AllocAligned(2 * leo8Unit)
	if len(shards) != data+parity {
		t.Fatalf("AllocAligned gave %d shards, the shape has %d", len(shards), data+parity)
	}
	for i, shard := range shards {
		if len(shard) != 2*leo8Unit || cap(shard) != 2*leo8Unit {
			t.Errorf("AllocAligned shard %d: %d bytes of capacity %d, want %d of %d",
				i, len(shard), cap(shard), 2*leo8Unit, 2*leo8Unit)
		}
	}
}
