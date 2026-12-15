//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"reflect"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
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
	// name is the name of the row the kernels came from, or the empty string where they came from a
	// kernel pair, which carries no name.
	name string
	// kernel writes the output of the multiply and never reads that output. addKernel reads the output
	// and binary XORs what addKernel computes into the bytes that stood there. tail is the masked kernel
	// of the bytes the block loop of kernel leaves. Only a row of the shape has a masked kernel.
	kernel, addKernel, tail gf256KernelFunc
	// call, addCall and tailCall are the slice entries of the three kernels above. Each entry takes the
	// coefficient argument arg, the bytes the call multiplies in in, and the bytes the call writes or
	// adds into in out. The lowering writes one entry beside every kernel of the shape, in both forms of
	// the kernel. The glue of an entry hands the machine code of the kernel of that entry two addresses.
	// The first is the address of the in argument of the entry and the second the address of the out
	// argument of the entry. The kernel sees those two addresses as its two shard lists of one entry
	// each, so a low level call builds no shard list anywhere.
	call, addCall, tailCall gf256SliceFunc
	// bytes is the bytes one iteration of the block loop of the pair covers.
	bytes int
	// mask is bytes minus one, which is the word a call rounds its byte count down by.
	mask int
	// args is the coefficient argument of the kernels of every coefficient, indexed by it.
	args [][]gf256Matrix
}

// gf256SliceFunc is the slice entry of a generated kernel of the shape 1x1. The entry codes the bytes
// [0, n) of in into out, reading the coefficient argument arg that belongs to the coefficient the call
// multiplies with. The kernel that writes its output and the build of the same kernel that binary XORs
// into its output take the same arguments. Each of the two has an entry of its own, which the lowering
// writes beside it.
type gf256SliceFunc = func(arg []gf256Matrix, in, out []byte, n int)

// gf256SliceEntry returns the slice entry the lowering wrote beside a generated kernel of the shape 1x1,
// or nil where the kernel is nil. The table the entry is read from is written in the same run of the
// lowering that writes the kernels. Every kernel of the shape that a dispatch table names therefore holds
// an entry. The caller multiplies the bytes of a kernel that answers nil with the portable loops instead.
// Those portable loops write the same bytes.
func gf256SliceEntry(kernel gf256KernelFunc) gf256SliceFunc {
	if kernel == nil {
		return nil
	}
	return gf256SliceOf1x1[gf256FuncEntry(kernel)]
}

// lowLevelKernels holds the kernel of every dispatch table of this package by its index in
// gf256Dispatches. The first call that needs one builds all of them, which is the only moment a low
// level call builds anything.
var lowLevelKernels = sync.OnceValue(func() *[len(gf256Dispatches)]lowLevelKernel {
	var out [len(gf256Dispatches)]lowLevelKernel
	one := []byte{0}
	rows := matrix{one}
	for i := range gf256Dispatches {
		d := &gf256Dispatches[i]
		k := &out[i]
		// The row of the shape wins over the kernel pair of the shape. A row names the setting of the
		// shape that measured fastest on a machine of the table, and a row may hold a masked kernel.
		// Where the table holds neither, the table has no kernel of this shape at all.
		r := lowLevelRow(d)
		if r == nil {
			s := gf256SmallOf(d, 1, 1)
			if s == nil {
				continue
			}
			k.kernel, k.addKernel, k.bytes = s.kernel, s.addKernel, s.bytes
		} else {
			k.name = r.name
			k.kernel, k.addKernel, k.tail, k.bytes = r.kernel, r.addKernel, r.tail, r.bytes
		}
		k.mask = k.bytes - 1
		k.call = gf256SliceEntry(k.kernel)
		k.addCall = gf256SliceEntry(k.addKernel)
		k.tailCall = gf256SliceEntry(k.tail)
		// The row of a coefficient-bit kernel holds the coefficients of one matrix inside itself and
		// reads no argument, so it serves no call of a free coefficient. Such a row has no pair of the
		// table family beside it either, so the table simply has no kernel here.
		shape := gf256Row{inputs: 1, outputs: 1}
		for c := 0; c < 256; c++ {
			one[0] = byte(c)
			k.args = append(k.args, gf256Argument(d, &shape, rows))
		}
	}
	return &out
})

// lowLevelRow returns the row of the shape 1x1 of a dispatch table, or nil where the table holds none.
// A row of the coefficient-bit family holds the parity coefficients of one matrix inside itself and reads
// no argument. A row of that family therefore serves no call of a free coefficient.
func lowLevelRow(d *gf256Dispatch) *gf256Row {
	for i := range d.rows {
		r := &d.rows[i]
		if r.inputs == 1 && r.outputs == 1 && !r.cbit {
			return r
		}
	}
	return nil
}

// lowLevelKernelChosen returns the kernel of the shape 1x1 that a low level call runs where no option took
// an instruction set away. The answer is nil where no dispatch table the CPU may run holds the shape. The
// once value keeps the answer, so such a call reads one pointer rather than walks the tables. The pointer
// the calls read is published beside the answer. Where no table holds the shape, that pointer names the
// stand-in below. No call multiplies with the stand-in, and the caller of such a call multiplies by table
// instead.
var lowLevelKernelChosen = sync.OnceValue(func() *lowLevelKernel {
	if k := lowLevelKernelIn(gf256Tables(0)); k != nil {
		lowLevelKernelReady.Store(k)
		return k
	}
	lowLevelKernelReady.Store(lowLevelKernelNone)
	return nil
})

// lowLevelKernelNone is the stand-in for a CPU whose dispatch tables hold no kernel of the shape 1x1. The
// fields of the stand-in are all at their zero value. Every call of the stand-in therefore answers that no
// kernel coded the bytes, the same answer a nil kernel gives the caller.
var lowLevelKernelNone = new(lowLevelKernel)

// lowLevelKernelReady is the kernel of the shape 1x1 that a value [LowLevel] built without options
// multiplies with, published by the first call that asks for it. A value that never had an option reads
// this pointer on every call. Such a value reaches the walk of the dispatch tables only until the walk
// has been run once.
var lowLevelKernelReady atomic.Pointer[lowLevelKernel]

// lowLevelKernelSlow is the kernel of the shape 1x1 that a value [LowLevel] built without options
// multiplies with before the answer has been published. lowLevelKernelSlow walks the dispatch tables once
// and publishes the answer for every call afterwards.
func lowLevelKernelSlow() *lowLevelKernel {
	return lowLevelKernelChosen()
}

// lowLevelKernelOf returns the kernel of the shape 1x1 that a low level call runs where the options took
// the instruction sets of off away. The answer is nil where no table left to the call holds the shape.
func lowLevelKernelOf(off isaMask) *lowLevelKernel {
	if off == 0 {
		return lowLevelKernelChosen()
	}
	// The list lives on the stack of this call, so a value built with options allocates nothing either.
	var list [len(gf256Dispatches)]*gf256Dispatch
	return lowLevelKernelIn(gf256TablesTo(list[:0], off))
}

// lowLevelKernelIn returns the kernel of the shape 1x1 of the first of the dispatch tables that holds
// the shape, or nil where none of them holds it. The tables come in the order of preference, which is
// the order New takes them in.
func lowLevelKernelIn(tables []*gf256Dispatch) *lowLevelKernel {
	kernels := lowLevelKernels()
	for _, d := range tables {
		for i := range gf256Dispatches {
			if &gf256Dispatches[i] == d && kernels[i].kernel != nil {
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
	if k.name != "" {
		return k.name
	}
	return gf256KernelFuncName(k.kernel)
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

// lowLevelGf256Code multiplies the bytes of in by c through the slice entry of the generated kernel k of
// the shape 1x1. lowLevelGf256Code returns the count of bytes it coded. The call names the form of the
// entry: the form that writes the product into out, or the form that binary XORs the product into out. The
// kernel covers the whole iterations of the block loop of the kernel. The masked kernel of the kernel
// covers what those iterations leave, where the kernel has a masked kernel. The return counts the bytes of
// the masked kernel too. The answer is 0 where no kernel serves the call. The answer is 0 where the entry
// of the form the call asked for is missing. The answer is 0 where the bytes of in do not reach one whole
// iteration of the kernel. The caller multiplies those bytes by table in each of those cases.
func lowLevelGf256Code(k *lowLevelKernel, c byte, in, out []byte, xor bool) int {
	if k == nil {
		return 0
	}
	call := k.call
	if xor {
		call = k.addCall
	}
	if call == nil {
		return 0
	}
	n := len(in) &^ k.mask
	if n == 0 {
		return 0
	}
	arg := k.args[c]
	call(arg, in, out, n)
	if n == len(in) || xor || k.tailCall == nil {
		// The masked kernel of the row writes its output, so the code uses the masked kernel only where
		// the call writes its output too. The caller multiplies what the masked kernel leaves by table,
		// and the caller likewise multiplies everything a call that adds into its output leaves.
		return n
	}
	return lowLevelGf256Tail(k, arg, in, out, n)
}

// lowLevelGf256Tail codes the bytes of in that stand past the n the block loop of the kernel covered.
// lowLevelGf256Tail uses the masked kernel of the kernel and the coefficient argument arg of the call. The
// return is the total count of bytes of in that the block loop and the masked kernel together coded. The
// masked kernel writes its output, so a call that reaches lowLevelGf256Tail writes its output too.
func lowLevelGf256Tail(k *lowLevelKernel, arg []gf256Matrix, in, out []byte, n int) int {
	k.tailCall(arg, in[n:], out[n:], len(in)-n)
	return len(in)
}
