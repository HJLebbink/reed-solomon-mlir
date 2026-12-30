package reedsolomon

import (
	"reflect"
	"slices"
	"testing"
)

// These tests cover the methods that only the upstream API has: EncodeIdx, ReconstructSome, Update
// and DecodeIdx. Each test checks the method against the call that a caller would otherwise make. A bug
// in the incremental path shows as a difference from the path every reader already takes.

// TestCodecOfTheShapeAnswersToBothInterfaces checks that the value New builds answers to every method
// of [Encoder] and of [Extensions]. A caller can therefore ask for the extensions of a codec it was
// handed as an encoder.
func TestCodecOfTheShapeAnswersToBothInterfaces(t *testing.T) {
	var enc Encoder = mustNew(t, 6, 2)
	ext, ok := enc.(Extensions)
	if !ok {
		t.Fatal("the codec of a shape does not answer to Extensions")
	}
	if ext.DataShards() != 6 || ext.ParityShards() != 2 || ext.TotalShards() != 8 {
		t.Fatalf("the shape reads back as %d+%d=%d", ext.DataShards(), ext.ParityShards(), ext.TotalShards())
	}
	if got := ext.ShardSizeMultiple(); got != 1 {
		t.Fatalf("the codec limits a shard length to a multiple of %d", got)
	}
	// The case checks the method sets themselves. A method that this package drops from an interface,
	// or a method this package adds on top of the upstream set, shows here. Otherwise the difference
	// shows only in a diff of the documentation.
	kinds := []struct {
		// iface is the interface whose method set the case checks.
		iface any
		// want names the methods upstream declares on it.
		want []string
	}{
		{(*Encoder)(nil), []string{
			"Encode", "EncodeIdx", "Verify", "Reconstruct", "ReconstructData",
			"ReconstructSome", "Update", "Split", "Join",
		}},
		{(*Extensions)(nil), []string{
			"ShardSizeMultiple", "DataShards", "ParityShards", "TotalShards",
			"AllocAligned", "DecodeIdx",
		}},
	}
	for _, kind := range kinds {
		typ := reflect.TypeOf(kind.iface).Elem()
		if typ.NumMethod() != len(kind.want) {
			t.Fatalf("%s has %d methods, upstream has %d", typ.Name(), typ.NumMethod(), len(kind.want))
		}
		for i := 0; i < typ.NumMethod(); i++ {
			name := typ.Method(i).Name
			if !slices.Contains(kind.want, name) {
				t.Fatalf("%s names %s, which upstream does not", typ.Name(), name)
			}
		}
	}
}

// addressOf is the address of the first byte of a shard, which is where the allocator placed it.
func addressOf(shard []byte) uintptr {
	return uintptr(reflect.ValueOf(shard).Pointer())
}
