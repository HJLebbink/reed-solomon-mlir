package reedsolomon

import (
	"bytes"
	"fmt"
	"slices"
	"testing"
)

// The names that leopard8_shared_test.go and leopard16_shared_test.go need from this package. The files
// upstream_test.go in testdata define them for upstream.
func leo8New(data, parity int) (Encoder, error)  { return newLeopard(&leo8, data, parity, &config{}) }
func leo16New(data, parity int) (Encoder, error) { return newLeopard(&leo16, data, parity, &config{}) }

func leo8FieldTables() [][]byte {
	leo8.build()
	var products []byte
	for exponent := range 256 {
		for element := range 256 {
			products = append(products, leo8.product(byte(element), byte(exponent)))
		}
	}
	return [][]byte{leo8.exp, leo8.log, leo8.skew, leo8.logWalsh, products}
}

func leo16FieldTables() [][]uint16 {
	leo16.build()
	return [][]uint16{leo16.log, leo16.exp, leo16.skew, leo16.logWalsh}
}

func leo16MulRow(exponent int) (row [512]uint16) {
	for b := range 256 {
		row[b] = leo16.product(uint16(b), uint16(exponent))
		row[256+b] = leo16.product(uint16(b)<<8, uint16(exponent))
	}
	return row
}

// leoCodes returns the Go code and every set of kernels of the CPU.
func leoCodes[E leoElement](field *leoField[E]) []leoCode[E] {
	codes := []leoCode[E]{{leoField: field}}
	for _, d := range tablesWith(func(d *gf256Dispatch) bool { return field.kernelsOf(d) != nil }) {
		set := field.kernelsOf(d)
		field.buildConstants(set, d.nibble != 0)
		codes = append(codes, leoCode[E]{leoField: field, kernels: set, xors: xorKernelOf(0)})
	}
	return codes
}

func tablesWith(has func(d *gf256Dispatch) bool) []*gf256Dispatch {
	return slices.DeleteFunc(gf256Tables(cpuISA), func(d *gf256Dispatch) bool { return !has(d) })
}

// The multiplies of [define], behind its butterflies leoIfft and leoFft.
const (
	leoMul    = leoFft + 1 + iota // x = c*y
	leoMulAdd                     // x ^= c*y
)

// define computes op element by element, without the code under test.
func define[E leoElement](field *leoField[E], op int, x, y []byte, exponent E) {
	width := field.bits / 8
	side := leoUnit / width
	for at := range len(x) / width {
		at = at/side*leoUnit + at%side
		read := func(buf []byte) (element E) {
			for i := range width {
				element |= E(buf[at+i*side]) << (8 * i)
			}
			return element
		}
		a, b := read(x), read(y)
		times := func(element E) E {
			if exponent == field.order && op < leoMul {
				return 0
			}
			return field.product(element, exponent)
		}
		switch op {
		case leoIfft:
			b ^= a
			a ^= times(b)
		case leoFft:
			a ^= times(b)
			b ^= a
		case leoMul:
			a = times(b)
		case leoMulAdd:
			a ^= times(b)
		}
		for i := range width {
			x[at+i*side], y[at+i*side] = byte(a>>(8*i)), byte(b>>(8*i))
		}
	}
}

// testLeoCodes uses buffers at odd addresses, with guard bytes around them that must not change.
func testLeoCodes[E leoElement](t *testing.T, field *leoField[E], exponents []E) {
	const guard = leoUnit + 1
	for index, code := range leoCodes(field) {
		name := fmt.Sprintf("code %d", index)
		r := &xorshift{1}
		check := func(where string, count, size int, run, want func(bufs [][]byte)) {
			t.Helper()
			old := make([][]byte, count)
			for i := range old {
				old[i] = r.bytes(size + 2*guard)
			}
			got, expected := cloneShards(old), cloneShards(old)
			inner := func(bufs [][]byte) [][]byte {
				cut := make([][]byte, len(bufs))
				for i, buf := range bufs {
					cut[i] = buf[guard : guard+size]
				}
				return cut
			}
			run(inner(got))
			want(inner(expected))
			for i := range got {
				if !bytes.Equal(got[i], expected[i]) {
					t.Fatalf("%s: %s of %d bytes writes byte %d of buffer %d wrong",
						name, where, size, firstDiff(got[i], expected[i])-guard, i)
				}
			}
		}
		for _, size := range []int{leoUnit, 2 * leoUnit, 3 * leoUnit, 7 * leoUnit} {
			for i, exponent := range exponents {
				for _, op := range []int{leoMul, leoMulAdd} {
					check(fmt.Sprintf("operation %d by %d", op, exponent), 2, size,
						func(bufs [][]byte) { code.mul(bufs[0], bufs[1], exponent, op == leoMulAdd) },
						func(bufs [][]byte) { define(field, op, bufs[0], bufs[1], exponent) })
				}
				across, second := exponents[(i+1)%len(exponents)], exponents[(i+3)%len(exponents)]
				if exponent == field.order || across == field.order || second == field.order {
					// The only case with zeros that a transform has.
					exponent, across, second = field.order, field.order, 3
				}
				call := new(leoCall)
				for _, op := range []int{leoIfft, leoFft} {
					// The first half of the buffers is the target. The second half is the source, or stays unused.
					for _, apart := range []bool{false, true} {
						lists := func(bufs [][]byte) (dst, src [][]byte) {
							half := len(bufs) / 2
							if apart {
								return bufs[:half], bufs[half:]
							}
							return bufs[:half], bufs[:half]
						}
						target := func(bufs [][]byte) [][]byte {
							dst, src := lists(bufs)
							for i := range dst {
								copy(dst[i], src[i])
							}
							return dst
						}
						check(fmt.Sprintf("the layer %d by %d, apart %t", op, exponent, apart), 12, size,
							func(bufs [][]byte) {
								dst, src := lists(bufs)
								code.layer(call, op, dst, src, exponent)
							},
							func(bufs [][]byte) {
								dst := target(bufs)
								for i := range 3 {
									define(field, op, dst[i], dst[i+3], exponent)
								}
							})
						check(fmt.Sprintf("the layers %d by %d, %d and %d, apart %t", op, exponent, across, second, apart), 16, size,
							func(bufs [][]byte) {
								dst, src := lists(bufs)
								code.layers(call, op, dst, src, []E{0, exponent, 0, across, 0, second})
							},
							func(bufs [][]byte) {
								dst := target(bufs)
								for i := range 2 {
									w, x, y, z := dst[i], dst[i+2], dst[i+4], dst[i+6]
									first := func() {
										define(field, op, w, x, exponent)
										define(field, op, y, z, second)
									}
									if op == leoIfft {
										first()
									}
									define(field, op, w, y, across)
									define(field, op, x, z, across)
									if op == leoFft {
										first()
									}
								}
							})
					}
				}
			}
		}
	}
}

func TestLeopardCodesFollowTheDefinition(t *testing.T) {
	leo8.build()
	leo16.build()
	testLeoCodes(t, &leo8, leo8.log)
	testLeoCodes(t, &leo16, append(slices.Clone(leo16.log[:64]), 0, 1, leo16.order-1, leo16.order))
}

// TestLeopardLayersMeetTwoMixesOfTheElementZero checks what the kernels of two layers rely on: the first two
// constants of a block are both 0 or both not, and the third never is.
func TestLeopardLayersMeetTwoMixesOfTheElementZero(t *testing.T) {
	leo8.build()
	leo16.build()
	testLeoMixes(t, &leo8)
	testLeoMixes(t, &leo16)
}

func testLeoMixes[E leoElement](t *testing.T, field *leoField[E]) {
	for stride := 1; 4*stride <= len(field.exp); stride *= 4 {
		for start := 0; start < len(field.exp); start += 4 * stride {
			skew := field.skew[start:]
			first, across, second := skew[stride-1], skew[2*stride-1], skew[3*stride-1]
			if (first == field.order) != (across == field.order) || second == field.order {
				t.Fatalf("GF(2^%d): the block at %d of stride %d holds %d, %d and %d",
					field.bits, start, stride, first, across, second)
			}
		}
	}
}

// TestLeopardKernelsFollowTheOptions checks every combination of options, for the kernels that a codec runs and for the
// bytes that it writes.
func TestLeopardKernelsFollowTheOptions(t *testing.T) {
	testLeoOptions(t, &leo8, WithLeopardGF(true))
	testLeoOptions(t, &leo16, WithLeopardGF16(true))
}

func testLeoOptions[E leoElement](t *testing.T, field *leoField[E], codec Option) {
	const data, parity, size = 12, 4, 4096 + leoUnit
	steps := []struct {
		off isaMask
		opt Option
	}{
		{isaGFNI512, WithGFNI(false)},
		{isaGFNI256, WithAVXGFNI(false)},
		{isaAVX2, WithAVX2(false)},
		{isaAVX512, WithAVX512(false)},
		{isaNEON, WithNEON(false)},
	}
	var want [][]byte
	for pick := range 1 << len(steps) {
		var off isaMask
		opts := []Option{codec}
		for i, step := range steps {
			if pick>>i&1 != 0 {
				off |= step.off
				opts = append(opts, step.opt)
			}
		}
		enc := mustNew(t, data, parity, opts...)
		var allowed []*leoKernels
		for _, d := range tablesWith(func(d *gf256Dispatch) bool { return field.kernelsOf(d) != nil }) {
			if d.isa&off == 0 {
				allowed = append(allowed, field.kernelsOf(d))
			}
		}
		// A codec without a set holds nil.
		allowed = append(allowed, nil)
		if enc.(*leopard[E]).kernels != allowed[0] {
			t.Errorf("GF(2^%d) without %#x: the codec runs a set that its options do not leave", field.bits, off)
		}
		coded := codedBlock(t, enc, data, parity, size, 1)
		if want == nil {
			want = coded
		}
		if !slices.EqualFunc(coded, want, bytes.Equal) {
			t.Errorf("GF(2^%d) without %#x: the parity differs", field.bits, off)
		}
		if why := rebuildDiffers(enc, coded, data-1); why != "" {
			t.Errorf("GF(2^%d) without %#x: %s", field.bits, off, why)
		}
	}
}
