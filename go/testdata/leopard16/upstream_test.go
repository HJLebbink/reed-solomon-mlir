package reedsolomon

// The names of upstream that go/leopard16_shared_test.go calls, for a run inside a copy of upstream.

func leo16New(data, parity int) (Encoder, error) {
	o := defaultOptions
	o.workAlloc = &defaultWorkAllocator{}
	return newFF16(data, parity, o)
}

func leo16FieldTables() [][]ffe {
	initConstants()
	return [][]ffe{logLUT[:], expLUT[:], fftSkew[:], logWalsh[:]}
}
