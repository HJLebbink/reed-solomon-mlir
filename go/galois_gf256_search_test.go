//go:build !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"strconv"
	"strings"
	"testing"
)

// The harness of the kernel search. `cargo xtask search gen` writes the variants worth timing into
// galois_gf256search_<arch>_test.go, a name that the .gitignore of the package lists. The test checks them, the
// benchmark times them, and `cargo xtask search pick` reads the output of the benchmark.

// searchVariants are the variants that gen kept, each as a dispatch table of one row. The variants of a shape stand one
// behind the other.
var searchVariants []gf256Dispatch

// gf256SearchCoefs are the parity coefficients of the default matrix of a shape. A coefficient-bit variant codes no
// others.
func gf256SearchCoefs(t testing.TB, r *gf256Row) []byte {
	return codecOf(t, mustNew(t, r.inputs, r.outputs)).parityCoefs
}

// TestGF256Search checks every variant against the portable kernel.
func TestGF256Search(t *testing.T) {
	rnd := &xorshift{state: 0x9E3779B97F4A7C15}
	for i := range searchVariants {
		d := &searchVariants[i]
		t.Run(d.name, func(t *testing.T) {
			if !cpuISA.runs(d.isa) {
				t.Skip("the CPU lacks an instruction set of this kernel")
			}
			r := &d.rows[0]
			coefs := gf256SearchCoefs(t, r)
			if !strings.Contains(d.name, "_cbit") {
				coefs = rnd.bytes(len(coefs))
			}
			gf256CheckPlan(t, []*gf256Dispatch{d}, r.inputs, r.outputs, coefs, true, rnd, gf256PlanLengths(r.bytes)...)
		})
	}
}

// BenchmarkGF256Search times every variant beside the kernel that an encoder of the shape runs today, which carries the
// name base. A run is named BenchmarkGF256Search/<shape>/<variant>/<size>.
func BenchmarkGF256Search(b *testing.B) {
	last := ""
	for i := range searchVariants {
		d := &searchVariants[i]
		r := &d.rows[0]
		coefs, shape := gf256SearchCoefs(b, r), benchShapeName(r.inputs, r.outputs)
		if shape != last {
			gf256SearchBench(b, shape+"/base", gf256Tables(cpuISA), r, coefs)
			last = shape
		}
		if cpuISA.runs(d.isa) {
			gf256SearchBench(b, shape+"/"+d.name, []*gf256Dispatch{d}, r, coefs)
		}
	}
}

// gf256SearchBench times the plan that tables give for the shape of r, over a short call and over the shard of a 1 MiB
// block. Every size is cut to 256 bytes, the widest block loop of all kernels, so that no variant runs a tail.
func gf256SearchBench(b *testing.B, name string, tables []*gf256Dispatch, r *gf256Row, coefs []byte) {
	p := gf256CallPlanOf(tables, r.inputs, r.outputs, coefs, true)
	for _, size := range []int{4096, benchShardSize(r.inputs)} {
		b.Run(name+"/"+strconv.Itoa(size), func(b *testing.B) {
			shards := block(r.inputs, r.outputs, size, &xorshift{state: 0x5EED})
			b.SetBytes(int64(size * len(shards)))
			for b.Loop() {
				p.code(shards[:r.inputs], shards[r.inputs:], 0, size&^255)
			}
		})
	}
}
