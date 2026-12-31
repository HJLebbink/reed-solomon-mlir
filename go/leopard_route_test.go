package reedsolomon

import (
	"fmt"
	"testing"
)

// TestNewAnswersTheCodecThatTheCountsAndOptionsAskFor uses shapes on both sides of 256 shards. The last Leopard option
// must win.
func TestNewAnswersTheCodecThatTheCountsAndOptionsAskFor(t *testing.T) {
	const matrix, gf8, gf16 = "*reedsolomon.reedSolomon", "*reedsolomon.leopard[uint8]", "*reedsolomon.leopard[uint16]"
	on8, on16, off8, off16 := WithLeopardGF(true), WithLeopardGF16(true), WithLeopardGF(false), WithLeopardGF16(false)
	for _, c := range []struct {
		data, parity int
		opts         []Option
		want         string
	}{
		{12, 4, nil, matrix},
		{255, 1, nil, matrix},
		{256, 0, nil, matrix},
		{257, 1, nil, gf16},
		{128, 129, nil, gf16},
		{12, 4, []Option{on16}, gf16},
		{257, 1, []Option{off16}, gf16},
		{12, 4, []Option{on8}, gf8},
		{250, 4, []Option{on8}, gf8},
		{256, 1, []Option{on8}, gf16},
		{12, 4, []Option{on16, on8}, gf8},
		{12, 4, []Option{on8, on16}, gf16},
		{12, 4, []Option{on16, off8}, matrix},
		{12, 4, []Option{on8, off16}, matrix},
		// Without parity, there is nothing for a Leopard codec to do.
		{12, 0, []Option{on16}, matrix},
		{12, 0, []Option{on8}, matrix},
	} {
		enc := mustNew(t, c.data, c.parity, c.opts...)
		if got := fmt.Sprintf("%T", enc); got != c.want {
			t.Errorf("New(%d, %d) with %d options built %s, want %s", c.data, c.parity, len(c.opts), got, c.want)
		}
		multiple := 64
		if c.want == matrix {
			multiple = 1
		}
		if got := enc.(Extensions).ShardSizeMultiple(); got != multiple {
			t.Errorf("%s takes shards of a multiple of %d bytes, want %d", c.want, got, multiple)
		}
	}
}
