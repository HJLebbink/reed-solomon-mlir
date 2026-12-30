//go:build !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"reflect"
	"runtime"
	"strings"
	"sync"
)

// This file holds the low level calls that use the generated kernels of the shape 1x1. The shape 1x1 is
// the multiply of one input shard and one output shard, so it is the shape of the calls of lowlevel.go.
// The dispatch tables of an architecture name the kernels they hold. A low level call runs the kernels of
// the first table its CPU may run that holds the shape. Where no table holds the shape, the call runs the
// portable loops of lowlevel.go instead.
//
// One pair of kernels serves every coefficient. A table kernel of the shape reads its coefficient
// argument. That argument of the shape is one word of the GFNI form or one 64-byte block of the nibble
// form. The arguments of all 256 coefficients are therefore built once and read by every call
// afterwards. The pair is the kernel that writes its output and the build of the same kernel that binary
// XORs into its output. These are the two forms the two low level calls need.

// lowLevelKernel is the kernel pair of the shape 1x1 of one dispatch table with its coefficient
// arguments.
type lowLevelKernel struct {
	// name is the name of the kernel that writes its output.
	name string
	// call and addCall are the slice entries of the two kernels. The first writes its output, and the second XORs into
	// it. An entry hands the kernel the addresses of its own arguments as the two shard lists, so a low level call
	// builds no list.
	call, addCall gf256SliceFunc
	// bytes is the bytes one iteration of the block loop of the pair covers.
	bytes int
	// args is the coefficient argument of the kernels of every coefficient, indexed by it.
	args [][]gf256Matrix
}

// gf256SliceFunc is the slice entry of a generated kernel of the shape 1x1. The entry codes the bytes
// [0, n) of in into out, reading the coefficient argument arg that belongs to the coefficient the call
// multiplies with. The kernel that writes its output and the build of the same kernel that binary XORs
// into its output take the same arguments. Each of the two has an entry of its own, which the lowering
// writes beside it.
type gf256SliceFunc = func(arg []gf256Matrix, in, out []byte, n int)

// gf256SliceEntry returns the slice entry that the lowering wrote beside a generated kernel of the shape 1x1.
func gf256SliceEntry(kernel gf256KernelFunc) gf256SliceFunc {
	return gf256SliceOf1x1[gf256FuncEntry(kernel)]
}

// lowLevelKernels holds the kernel of every dispatch table of this package by its index in
// gf256Dispatches. The first call that needs one builds all of them, which is the only moment a low
// level call builds anything.
var lowLevelKernels = sync.OnceValue(func() *[len(gf256Dispatches)]lowLevelKernel {
	var out [len(gf256Dispatches)]lowLevelKernel
	for i := range gf256Dispatches {
		d := &gf256Dispatches[i]
		k := &out[i]
		s := gf256SmallOf(d, 1, 1)
		if s == nil {
			continue
		}
		k.name, k.bytes = gf256KernelFuncName(s.kernel), s.bytes
		k.call, k.addCall = gf256SliceEntry(s.kernel), gf256SliceEntry(s.addKernel)
		for c := range 256 {
			k.args = append(k.args, gf256Argument(d, []byte{byte(c)}, 1, 0, 1, 0, 1))
		}
	}
	return &out
})

// lowLevelKernelChosen is the kernel of the shape 1x1 of a call whose options took nothing away.
var lowLevelKernelChosen = sync.OnceValue(func() *lowLevelKernel {
	return lowLevelKernelIn(gf256Tables(cpuISA))
})

// lowLevelKernelOf returns the kernel of the shape 1x1 that a low level call runs where the options took
// the instruction sets of off away. The answer is nil where no table left to the call holds the shape.
func lowLevelKernelOf(off isaMask) *lowLevelKernel {
	if off == 0 {
		return lowLevelKernelChosen()
	}
	return lowLevelKernelIn(gf256Tables(cpuISA &^ off))
}

// lowLevelKernelIn returns the kernel of the shape 1x1 of the first of the dispatch tables that holds
// the shape, or nil where none of them holds it. The tables come in the order of preference, which is
// the order New takes them in.
func lowLevelKernelIn(tables []*gf256Dispatch) *lowLevelKernel {
	kernels := lowLevelKernels()
	for _, d := range tables {
		for i := range gf256Dispatches {
			if &gf256Dispatches[i] == d && kernels[i].call != nil {
				return &kernels[i]
			}
		}
	}
	return nil
}

// lowLevelKernelNameOf is the name of the code that a low level call multiplies with where the options
// took the instruction sets of off away. The answer names the generated kernel of the shape 1x1 where a
// dispatch table left to the call holds one. The answer names the portable kernel where no table left to
// the call holds a kernel of the shape.
func lowLevelKernelNameOf(off isaMask) string {
	k := lowLevelKernelOf(off)
	if k == nil {
		return tableKernel{}.name()
	}
	return k.name
}

// gf256FuncEntry is the entry point of a function value, which is the key the table of slice entries is
// held under. Two values of one generated function answer the same entry, so the dispatch table that names
// a kernel and the table of entries agree on which kernel a call is.
func gf256FuncEntry(kernel gf256KernelFunc) uintptr {
	return reflect.ValueOf(kernel).Pointer()
}

// gf256KernelFuncName is the name of the generated function a kernel field holds. The lowering builds
// that name from the target, the shape, the vector count and the hoisting of the kernel, so it states
// which kernel of which table a call runs.
func gf256KernelFuncName(kernel gf256KernelFunc) string {
	f := runtime.FuncForPC(reflect.ValueOf(kernel).Pointer())
	if f == nil {
		return "<unknown>"
	}
	name := f.Name()
	if i := strings.LastIndexByte(name, '.'); i >= 0 {
		name = name[i+1:]
	}
	return name
}

// lowLevelGf256Code multiplies the bytes of in by c through the kernel k and returns the count of bytes it coded, which
// is a whole count of iterations of its block loop. The caller multiplies the rest by table. A nil k codes nothing.
func lowLevelGf256Code(k *lowLevelKernel, c byte, in, out []byte, xor bool) int {
	if k == nil {
		return 0
	}
	n := len(in) &^ (k.bytes - 1)
	switch {
	case n == 0:
	case xor:
		k.addCall(k.args[c], in, out, n)
	default:
		k.call(k.args[c], in, out, n)
	}
	return n
}
