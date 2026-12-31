package reedsolomon

import "bytes"

// The names of upstream that go/leopard8_shared_test.go calls, for a run inside a copy of upstream.

func leo8New(data, parity int) (Encoder, error) {
	o := defaultOptions
	o.workAlloc = &defaultWorkAllocator{}
	return newFF8(data, parity, o)
}

func leo8FieldTables() [][]byte {
	initConstants8()
	var products [][]byte
	for i := range mul8LUTs {
		products = append(products, leo8Bytes(mul8LUTs[i].Value[:]))
	}
	return [][]byte{
		leo8Bytes(expLUT8[:]), leo8Bytes(logLUT8[:]), leo8Bytes(fftSkew8[:]), leo8Bytes(logWalsh8[:]),
		bytes.Join(products, nil),
	}
}

// leo8Bytes copies a field table into bytes, which is how the file carries it.
func leo8Bytes[T ~uint8](in []T) []byte {
	out := make([]byte, len(in))
	for i, v := range in {
		out[i] = byte(v)
	}
	return out
}
