package reedsolomon

import (
	"reflect"
	"testing"
)

// TestLeopard8MethodSet covers [Encoder] and [Extensions] on the codec type. A method renamed or
// retyped here then fails this test. Without this test, [New] would hand out a codec that misses the
// method.
func TestLeopard8MethodSet(t *testing.T) {
	var codec any = leo8Codec(t, 5, 3)
	encoder := reflect.TypeOf((*Encoder)(nil)).Elem()
	extensions := reflect.TypeOf((*Extensions)(nil)).Elem()
	have := reflect.TypeOf(codec)
	for _, iface := range []reflect.Type{encoder, extensions} {
		if !have.Implements(iface) {
			t.Fatalf("%T does not answer %s", codec, iface)
		}
		for i := range iface.NumMethod() {
			want := iface.Method(i)
			got, found := have.MethodByName(want.Name)
			if !found {
				t.Fatalf("%T has no method %s of %s", codec, want.Name, iface)
			}
			if stripped := leo8MethodType(got.Type); stripped != want.Type {
				t.Errorf("%T method %s: %v, %s asks %v", codec, want.Name, stripped, iface, want.Type)
			}
		}
	}
}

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

// leo8MethodType is the signature a method has on its type without the receiver, which is the form an
// interface names.
func leo8MethodType(method reflect.Type) reflect.Type {
	in := make([]reflect.Type, 0, method.NumIn())
	for i := 1; i < method.NumIn(); i++ {
		in = append(in, method.In(i))
	}
	out := make([]reflect.Type, 0, method.NumOut())
	for i := range method.NumOut() {
		out = append(out, method.Out(i))
	}
	return reflect.FuncOf(in, out, method.IsVariadic())
}
