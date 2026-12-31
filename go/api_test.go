package reedsolomon

import (
	"reflect"
	"slices"
	"testing"
)

// These tests compare the calls that work step by step with one call for the whole block.

// TestCodecOfTheShapeAnswersToBothInterfaces compares the methods of the interfaces with those of upstream.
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
	// A method too many or too few would break a program that implements or wraps the interface.
	kinds := []struct {
		iface any
		// want lists the methods of upstream.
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

func addressOf(shard []byte) uintptr {
	return uintptr(reflect.ValueOf(shard).Pointer())
}
