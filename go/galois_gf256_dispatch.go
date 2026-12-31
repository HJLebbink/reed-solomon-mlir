package reedsolomon

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"reflect"
	"runtime"
	"strings"
	"sync"
)

// The generated files fill gf256Dispatches: one table of kernels per set of instruction sets, the fastest first.
// docs/dispatch.md describes how a shape finds its kernel.

// gf256KernelFunc codes the bytes [start, start+n) of every shard. n is a multiple of the pass, which is the count of
// bytes per shard that one iteration of its loop codes. A masked kernel takes any n below that. matrix comes from
// [gf256Argument].
//
// The kernel checks nothing. A wrong length makes it write outside of a shard.
type gf256KernelFunc = func(matrix []gf256Matrix, in, out [][]byte, start, n int)

// gf256Row is a kernel for one shape.
type gf256Row struct {
	inputs, outputs int
	// bytes is the pass of the kernel, a power of two.
	bytes int
	// fixed is the matrix that is built into the kernel, or nil for a kernel that takes any matrix.
	fixed  []byte
	kernel gf256KernelFunc
	// tail is the masked kernel, which codes fewer bytes than a pass, or nil.
	tail gf256KernelFunc
	// addKernel adds to the outputs, where kernel overwrites them. It is nil where there is no such kernel.
	addKernel gf256KernelFunc
}

// gf256Dispatch holds the kernels for one set of instruction sets. A field is empty or nil where it has none, and the
// search goes on in the next table.
type gf256Dispatch struct {
	// name appears only in tests.
	name string
	// isa is what a CPU needs for these kernels.
	isa isaMask
	// nibble is half the length of a coefficient in the argument of a kernel, in bytes. It is 0 for GFNI, which reads
	// one word per coefficient. See [gf256Argument].
	nibble int
	// rows are in order of preference for each shape.
	rows []gf256Row
	// small has a kernel pair for each shape up to gf256GroupMax inputs and outputs.
	small []gf256Small
	one   *gf256One
	xor   *xorKernel
	// leo8 and leo16 are the kernels of the Leopard codecs of GF(2^8) and GF(2^16).
	leo8, leo16 *leoKernels
}

// gf256One is the kernel pair of the shape 1x1 for two plain slices.
type gf256One struct {
	bytes int
	// addKernel adds to out, where kernel overwrites it.
	kernel, addKernel gf256SliceFunc
}

type gf256SliceFunc = func(matrix []gf256Matrix, in, out []byte, n int)

// gf256TableOf returns the first table for this CPU and these options that has what the caller needs, or nil.
func gf256TableOf(off isaMask, has func(d *gf256Dispatch) bool) *gf256Dispatch {
	isa := cpuISA &^ off
	for i := range gf256Dispatches {
		if d := &gf256Dispatches[i]; isa.runs(d.isa) && has(d) {
			return d
		}
	}
	return nil
}

// goroutineLimit returns the limits of upstream.
func (d *gf256Dispatch) goroutineLimit() int {
	switch {
	case runtime.GOARCH == "arm64":
		return 16
	case d.nibble == 0:
		return 4
	}
	return 8
}

// gf256Small is a kernel pair for one shape: kernel overwrites the outputs, and addKernel adds to them.
type gf256Small struct {
	inputs, outputs int
	// bytes is the pass of both kernels, at most 64.
	bytes             int
	kernel, addKernel gf256KernelFunc
	// The same pair with a longer pass, or zero values. It codes the most of a long shard, and the kernels above the
	// rest.
	wideBytes                 int
	wideKernel, wideAddKernel gf256KernelFunc
}

// gf256Kernel is the kernel of a codec whose CPU has a table.
type gf256Kernel struct {
	// plan is the encode.
	plan *gf256Plan
	// isa selects the tables for all other codings.
	isa isaMask
}

func (k *gf256Kernel) spread() kernelSpread {
	return kernelSpread{roundBytes: max(k.plan.bytes, cacheLine), goroutineLimit: k.plan.goroutineLimit}
}

// name is the name of the kernel function, or the shape where several kernels share the work.
func (k *gf256Kernel) name() string {
	if len(k.plan.parts) > 1 {
		return fmt.Sprintf("groups of %dx%d", k.plan.inputs, k.plan.outputs)
	}
	return gf256KernelFuncName(k.plan.parts[0].kernel)
}

// gf256KernelFuncName returns the name of the assembly function behind a kernel.
func gf256KernelFuncName(kernel gf256KernelFunc) string {
	name := runtime.FuncForPC(reflect.ValueOf(kernel).Pointer()).Name()
	return name[strings.LastIndexByte(name, '.')+1:]
}

func (k *gf256Kernel) code(coefs []byte, inputs [][]byte, outputs [][]byte, start, stop int, clear bool) {
	plan := k.plan
	if clear != plan.clear || !bytes.Equal(coefs, plan.coefs) {
		plan = gf256PlanCached(k.isa, len(inputs), len(outputs), coefs, clear)
	}
	if plan == nil {
		tableKernel{}.code(coefs, inputs, outputs, start, stop, clear)
		return
	}
	plan.code(inputs, outputs, start, stop)
}

// gf256KernelOf returns the kernel of a codec with the parity rows coefs. off holds the instruction sets that the
// options forbid.
func gf256KernelOf(coefs []byte, inputs, outputs int, off isaMask) kernel {
	isa := cpuISA &^ off
	if plan := gf256CallPlanOf(gf256Tables(isa), inputs, outputs, coefs, true); plan != nil {
		return &gf256Kernel{plan: plan, isa: isa}
	}
	return tableKernel{}
}

func gf256SmallOf(d *gf256Dispatch, inputs, outputs int) *gf256Small {
	for i := range d.small {
		if s := &d.small[i]; s.inputs == inputs && s.outputs == outputs {
			return s
		}
	}
	return nil
}

// gf256Matrix is a word of the argument of a kernel. Its size keeps the argument aligned for the vector loads.
type gf256Matrix = uint64

// gf256Argument turns a part of the matrix coefs, with stride coefficients per row, into the form that the kernels
// read.
//
// The coefficient of input j and output i is entry j*outputs+i. An entry is the word of [gf256AffineBlock] for GFNI,
// and otherwise the block of [gf256NibbleBlock].
func gf256Argument(d *gf256Dispatch, coefs []byte, stride, inFrom, inputs, outFrom, outputs int) []gf256Matrix {
	words := 1
	if d.nibble != 0 {
		words = 2 * d.nibble / 8
	}
	matrix := make([]gf256Matrix, inputs*outputs*words)
	for i := range outputs {
		row := coefs[(outFrom+i)*stride+inFrom:]
		for j, coef := range row[:inputs] {
			at := matrix[(j*outputs+i)*words:]
			if d.nibble == 0 {
				at[0] = gf256Affine(coef)
				continue
			}
			gf256NibbleBlock(&mulTable[coef], at[:words])
		}
	}
	return matrix
}

// gf256NibbleBlock writes the two tables that a kernel uses to multiply by a constant: the products of the 16 low
// nibbles, then those of the 16 high nibbles. row[b] is the product of the constant and b, in any field.
//
// A shuffle instruction looks up each 16 bytes of a register on its own. Each table is therefore repeated until it
// fills half of the block.
func gf256NibbleBlock(row *[256]byte, block []uint64) {
	low := [2]uint64{binary.LittleEndian.Uint64(row[0:]), binary.LittleEndian.Uint64(row[8:])}
	var high [2]uint64
	for k := range 16 {
		high[k/8] |= uint64(row[k<<4]) << (8 * (k % 8))
	}
	half := len(block) / 2
	for w := range half {
		block[w] = low[w%2]
		block[half+w] = high[w%2]
	}
}

func gf256Affine(c byte) uint64 {
	return gf256AffineWords()[c]
}

// gf256AffineWords holds the word of [gf256AffineBlock] for every constant.
var gf256AffineWords = sync.OnceValue(func() *[256]uint64 {
	words := new([256]uint64)
	for c := range words {
		gf256AffineBlock(&mulTable[c], words[c:])
	}
	return words
})

// gf256AffineBlock writes the 8x8 bit matrix with which the GFNI instruction multiplies by a constant. row[b] is the
// product of the constant and b, in any field.
//
// Byte k of the word, counted from the high byte, says which input bits reach output bit k. The products of the eight
// single bits determine all of it.
func gf256AffineBlock(row *[256]byte, block []uint64) {
	var word uint64
	for bit := range 8 {
		for k := range 8 {
			word |= uint64(row[1<<bit]>>(7-k)&1) << (8*k + bit)
		}
	}
	block[0] = word
}

// gf256Tables returns the tables that isa can run, the fastest first.
func gf256Tables(isa isaMask) []*gf256Dispatch {
	var out []*gf256Dispatch
	for i := range gf256Dispatches {
		if d := &gf256Dispatches[i]; isa.runs(d.isa) {
			out = append(out, d)
		}
	}
	return out
}
