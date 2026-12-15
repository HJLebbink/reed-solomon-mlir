package reedsolomon

import (
	"errors"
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

// leoRouteErrCase names one call of New that no codec is to take, and the error that has to refuse it.
type leoRouteErrCase struct {
	data, parity int
	opts         []Option
	want         error
}

// leoRouteErrCases are the shapes past the two counts a codec holds. The list holds counts that are no
// counts and a sum that overflows. The list holds counts past the field of the codec the route chose
// and counts that no group rule of a transform fits.
var leoRouteErrCases = []leoRouteErrCase{
	{data: 0, parity: 1, want: ErrInvShardNum},
	{data: -1, parity: 1, want: ErrInvShardNum},
	{data: 1, parity: -1, want: ErrInvShardNum},
	{data: -12, parity: -4, want: ErrInvShardNum},
	{data: 0, parity: 1, opts: []Option{WithLeopardGF16(true)}, want: ErrInvShardNum},
	{data: 12, parity: -1, opts: []Option{WithLeopardGF(true)}, want: ErrInvShardNum},

	// A shape of no parity shard that the route sends to the codec of GF(2^16) because of its count:
	// that codec codes nothing without a parity shard and says so.
	{data: 257, parity: 0, want: ErrInvShardNum},
	{data: 1000, parity: 0, want: ErrInvShardNum},
	{data: 257, parity: 0, opts: []Option{WithLeopardGF16(true)}, want: ErrInvShardNum},

	// Counts above what the field of the codec it chose holds.
	{data: 65536, parity: 1, want: ErrMaxShardNum},
	{data: 32768, parity: 32769, want: ErrMaxShardNum},
	{data: 1 << 29, parity: 1 << 29, want: ErrMaxShardNum},

	// A shape whose counts pass what the group rule of a transform fits names a count of buffers the
	// transform of either Leopard codec cannot hold. The one data shard with 255 parity shards fits the
	// field of eight bits. That shape does not fit the group rule of that field's transform, so the
	// option, not the counts, reaches the error.
	{data: 1, parity: 255, opts: []Option{WithLeopardGF(true)}, want: ErrInvShardCombo},
	{data: 1, parity: 65535, want: ErrInvShardCombo},
	{data: 32769, parity: 32767, want: ErrInvShardCombo},
	{data: 40000, parity: 20000, opts: []Option{WithLeopardGF16(true)}, want: ErrInvShardCombo},
	{data: 5000, parity: 50000, opts: []Option{WithLeopardGF(true)}, want: ErrInvShardCombo},
}

// TestNewRefusesTheShapesNoCodecTakes checks that every shape of leoRouteErrCases answers the error its
// condition names. The check also covers the two checks that the counts themselves fail, which come
// before any option is read.
//
// The invariant the test guards: [New] judges a shape by the counts first and by the codec after. The
// error of a shape that is no shape at all therefore does not depend on which codec was asked for the
// shape.
func TestNewRefusesTheShapesNoCodecTakes(t *testing.T) {
	for _, c := range leoRouteErrCases {
		_, err := New(c.data, c.parity, c.opts...)
		if !errors.Is(err, c.want) {
			t.Errorf("New(%d, %d) with %d options answered %v, want %v",
				c.data, c.parity, len(c.opts), err, c.want)
			continue
		}
		if err := errors.Unwrap(err); err != nil {
			t.Errorf("New(%d, %d) answered %q above the sentinel %q, which the route does not add",
				c.data, c.parity, err, c.want)
		}
	}
}

// TestLeopardCodecsOfAFittingShapeCodeAndRebuild codes and rebuilds one block of each codec that the
// route answers with. The check makes the route above more than a list of types. A codec that came
// back for a shape has to code that shape.
//
// The invariant the test guards: every codec that [New] answers for one of the shapes of leoRouteCases
// codes a block and rebuilds the lost shards of the block. The two Leopard codecs answer the shard
// length that they name, so a shard of that length is coded without an error.
func TestLeopardCodecsOfAFittingShapeCodeAndRebuild(t *testing.T) {
	const size = 4096
	for _, c := range leoRouteCases {
		if c.parity == 0 {
			continue
		}
		enc, err := New(c.data, c.parity, c.opts...)
		if err != nil {
			t.Errorf("New(%d, %d): %v", c.data, c.parity, err)
			continue
		}
		shards := make([][]byte, c.data+c.parity)
		for i := range shards {
			shards[i] = make([]byte, size)
		}
		for i := range c.data {
			for j := range shards[i] {
				shards[i][j] = byte(i*7 + j*11 + 3)
			}
		}
		if err := enc.Encode(shards); err != nil {
			t.Errorf("Encode of the %s codec of %d+%d shards: %v",
				c.want, c.data, c.parity, err)
			continue
		}
		// The lost set holds one data shard, and two parity shards as well where the shape has parity
		// shards to spare. That loss is covered by the parity shards of the shape and makes the call
		// rebuild data bytes rather than parity alone.
		lost := []int{1 % c.data}
		if c.parity > 2 {
			lost = append(lost, c.data, c.data+c.parity-1)
		}
		want := make([][]byte, len(shards))
		for i := range shards {
			want[i] = append([]byte(nil), shards[i]...)
		}
		for _, shard := range lost {
			shards[shard] = nil
		}
		if err := enc.Reconstruct(shards); err != nil {
			t.Errorf("Reconstruct of the %s codec of %d+%d shards: %v",
				c.want, c.data, c.parity, err)
			continue
		}
		for i := range shards {
			if string(shards[i]) != string(want[i]) {
				t.Errorf("shard %d of the %s codec of %d+%d shards came back other than it was coded",
					i, c.want, c.data, c.parity)
				break
			}
		}
	}
}
