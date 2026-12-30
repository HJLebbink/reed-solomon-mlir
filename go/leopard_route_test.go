package reedsolomon

import (
	"testing"
)

// The route that [New] takes between the three codecs of the package. Which of the three codecs codes a
// block follows the two shard counts and the two Leopard options. The route decides more than the codec.
// The shard length a codec accepts and the errors that refuse a shape come with the codec the route
// picked. A shard of a Leopard block holds a whole count of the units its transform deals in. A shape
// has to fit the group rule of that transform as well.
//
// The files of these two tests name the codecs by the type that [New] answers with. The record file of
// the route cannot pin that name down. The record carries the shard counts and the shard size multiple
// of a codec, and those are the answers a caller reads.

// leoRouteCodec names the codec a call built, and says the shard length it accepts, in the words that a
// failure message compares.
func leoRouteCodec(enc Encoder) (name string, multiple int) {
	switch codec := enc.(type) {
	case *reedSolomon:
		return "matrix", codec.ShardSizeMultiple()
	case *leopardFF16:
		return "GF(2^16)", codec.ShardSizeMultiple()
	case *leopardFF8:
		return "GF(2^8)", codec.ShardSizeMultiple()
	case nil:
		return "none", 0
	}
	return "an unexpected codec", -1
}

// leoRouteCase names one call of New and the codec it has to answer with.
type leoRouteCase struct {
	data, parity int
	opts         []Option
	want         string
	multiple     int
}

// leoRouteCases are the shapes on both sides of the 256 shards that the field of eight bits ends at.
// The cases cover every script of the two Leopard options that a caller can hand: each option alone,
// each turned off again, and both in both orders. The scripts of both options in both orders are where
// the rule that the last one decides shows.
var leoRouteCases = []leoRouteCase{
	// A shape no Leopard option asked for is coded by the matrix codec, until its two counts pass 256.
	{data: 12, parity: 4, want: "matrix", multiple: 1},
	{data: 5, parity: 3, want: "matrix", multiple: 1},
	{data: 255, parity: 1, want: "matrix", multiple: 1},
	{data: 128, parity: 128, want: "matrix", multiple: 1},
	{data: 256, parity: 0, want: "matrix", multiple: 1},
	{data: 257, parity: 1, want: "GF(2^16)", multiple: 64},
	{data: 128, parity: 129, want: "GF(2^16)", multiple: 64},
	{data: 300, parity: 4, want: "GF(2^16)", multiple: 64},

	// The option of GF(2^16) asks for that codec at any count, and the one that turns it off again
	// leaves the shape where no option had been.
	{data: 12, parity: 4, opts: []Option{WithLeopardGF16(true)}, want: "GF(2^16)", multiple: 64},
	{data: 12, parity: 4, opts: []Option{WithLeopardGF16(false)}, want: "matrix", multiple: 1},
	{data: 250, parity: 4, opts: []Option{WithLeopardGF16(true)}, want: "GF(2^16)", multiple: 64},
	{data: 257, parity: 1, opts: []Option{WithLeopardGF16(false)}, want: "GF(2^16)", multiple: 64},

	// The option of GF(2^8) asks for a Leopard codec at any count and picks the field by the counts.
	{data: 12, parity: 4, opts: []Option{WithLeopardGF(true)}, want: "GF(2^8)", multiple: 64},
	{data: 60, parity: 20, opts: []Option{WithLeopardGF(true)}, want: "GF(2^8)", multiple: 64},
	{data: 250, parity: 4, opts: []Option{WithLeopardGF(true)}, want: "GF(2^8)", multiple: 64},
	{data: 256, parity: 1, opts: []Option{WithLeopardGF(true)}, want: "GF(2^16)", multiple: 64},
	{data: 300, parity: 28, opts: []Option{WithLeopardGF(true)}, want: "GF(2^16)", multiple: 64},
	{data: 12, parity: 4, opts: []Option{WithLeopardGF(false)}, want: "matrix", multiple: 1},

	// Where a caller hands both, the last of the two decides, and either turned off unasks the shape.
	{data: 12, parity: 4, opts: []Option{WithLeopardGF16(true), WithLeopardGF(true)}, want: "GF(2^8)", multiple: 64},
	{data: 12, parity: 4, opts: []Option{WithLeopardGF(true), WithLeopardGF16(true)}, want: "GF(2^16)", multiple: 64},
	{data: 300, parity: 28, opts: []Option{WithLeopardGF(true), WithLeopardGF16(true)}, want: "GF(2^16)", multiple: 64},
	{data: 12, parity: 4, opts: []Option{WithLeopardGF16(true), WithLeopardGF(false)}, want: "matrix", multiple: 1},
	{data: 12, parity: 4, opts: []Option{WithLeopardGF(true), WithLeopardGF16(false)}, want: "matrix", multiple: 1},
	{data: 12, parity: 4, opts: []Option{WithLeopardGF(true), WithLeopardGF16(true), WithLeopardGF(true)},
		want: "GF(2^8)", multiple: 64},

	// A shape without a parity shard has nothing to code, so a Leopard option asks for nothing there.
	{data: 12, parity: 0, opts: []Option{WithLeopardGF16(true)}, want: "matrix", multiple: 1},
	{data: 12, parity: 0, opts: []Option{WithLeopardGF(true)}, want: "matrix", multiple: 1},
}

// TestNewAnswersTheCodecThatTheCountsAndOptionsAskFor builds every shape of leoRouteCases and checks the
// codec that came back and the shard length that codec accepts.
//
// The invariant the test guards: the codec of a shape follows the two counts and the last Leopard option
// alone. The codec also answers the shard length its transform deals in. The length is a whole byte of
// the matrix codec or a whole 64 byte unit of either Leopard codec.
func TestNewAnswersTheCodecThatTheCountsAndOptionsAskFor(t *testing.T) {
	for _, c := range leoRouteCases {
		enc, err := New(c.data, c.parity, c.opts...)
		if err != nil {
			t.Errorf("New(%d, %d) with %d options: %v", c.data, c.parity, len(c.opts), err)
			continue
		}
		name, multiple := leoRouteCodec(enc)
		if name != c.want {
			t.Errorf("New(%d, %d) with %d options built %s, want %s",
				c.data, c.parity, len(c.opts), name, c.want)
			continue
		}
		if multiple != c.multiple {
			t.Errorf("the %s codec of %d+%d shards accepts a multiple of %d, want %d",
				name, c.data, c.parity, multiple, c.multiple)
		}
	}
}
