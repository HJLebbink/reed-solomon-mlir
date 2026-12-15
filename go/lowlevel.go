package reedsolomon

import (
	"encoding/binary"
	"fmt"
	"sync/atomic"
)

// This file is the low level view of the field: the two calls that multiply a slice of bytes by one
// coefficient, and the inverse of an element. An encoder codes whole blocks and chooses its own
// kernel. The two calls of this file serve a caller that already knows the bytes it wants multiplied.
// A storage server that repairs a shard is such a caller: the server multiplies one buffer by one
// coefficient.
//
// A call names the bytes with two slices instead of with a shard layout, so what it multiplies is
// what the caller handed it. The bytes of out past len(in) are its own business: a call never
// touches them, so a caller that keeps a header or a trailer there keeps them too.
//
// Both calls run the fastest code this package has for the machine. Where a dispatch table the CPU may
// run holds the shape 1x1, the generated kernel of that shape multiplies the whole iterations of the
// block loop. The build that binary XORs into the output does the same for the call that adds. Where
// no table holds the shape, the portable loops of this file do the work, one table per coefficient,
// eight bytes at a time. Neither path builds anything per call once the table of a coefficient has
// been built, which the first call of that coefficient does.
//
// The instruction set options of [LowLevel.WithOptions] apply to both calls. A call leaves out every
// dispatch table built with an instruction set that the options took away, exactly as [New] does for a
// codec.

// LowLevel multiplies slices of bytes in GF(2^8). Build one value and reuse it: it holds no state
// that a call changes, so one value serves any number of goroutines.
type LowLevel struct {
	// cfg is the configuration that WithOptions left in the value, or nil for the configuration
	// New starts from. The instruction set options choose the dispatch table that both calls
	// multiply with. A low level call names the bytes it multiplies outright, so an option that
	// names anything else is ignored.
	cfg *config
	// kernel is the generated kernel of the shape 1x1 that the calls of this value multiply with,
	// which WithOptions found once. A value no WithOptions call touched holds nil here and takes the
	// kernel of the CPU, which the package keeps for every such value.
	kernel *lowLevelKernel
}

// WithOptions makes opts the configuration of the value, on top of the configuration New starts
// from. Options that do not apply to the calls of this type are ignored. This should not be called
// concurrent with other calls.
func (l *LowLevel) WithOptions(opts ...Option) {
	cfg := defaultConfig()
	for _, opt := range opts {
		opt(&cfg)
	}
	l.cfg = &cfg
	// WithOptions finds the kernel here rather than on every call. The options can leave the value with
	// a table other than the one of the CPU, and the choice of a table is a walk of the tables.
	l.kernel = lowLevelKernelOf(cfg.isaOff)
}

// isaOff is the set of instruction sets that the options handed to [LowLevel.WithOptions] took away,
// or the empty set where the value was built without options.
func (l LowLevel) isaOff() isaMask {
	if l.cfg == nil {
		return 0
	}
	return l.cfg.isaOff
}

// gf256Kernel is the generated kernel of the shape 1x1 that the calls of this value multiply with, read
// from the value. The value holds the kernel that [LowLevel.WithOptions] left in it. A value that no
// WithOptions call touched answers the kernel of the CPU, which the package keeps for every such value.
// The answer is nil where the kernel of the CPU is not published yet. [LowLevel.resolveKernel] is the
// call that publishes it.
func (l LowLevel) gf256Kernel() *lowLevelKernel {
	if l.cfg != nil {
		return l.kernel
	}
	return lowLevelKernelReady.Load()
}

// resolveKernel is the kernel of the shape 1x1 of a call whose [LowLevel.gf256Kernel] answered nil. For
// a value that no WithOptions call touched, resolveKernel answers the kernel of the CPU. That call
// publishes the kernel for every call of such a value afterwards. For a value the options touched,
// resolveKernel answers the kernel that the options left in the value. Every call of a value built
// without options takes resolveKernel until the kernel of the CPU has been published. A value the
// options touched never takes resolveKernel once WithOptions has run.
func (l LowLevel) resolveKernel() *lowLevelKernel {
	if l.cfg != nil {
		return l.kernel
	}
	return lowLevelKernelSlow()
}

// KernelName is the name of the code that the calls of this value multiply with. The answer names the
// generated kernel of the shape 1x1 of the dispatch table that the CPU serves and that the instruction
// set options of [LowLevel.WithOptions] left standing. The answer names the portable kernel where no
// table is left to the value.
func (l LowLevel) KernelName() string {
	return lowLevelKernelNameOf(l.isaOff())
}

// GalMulSlice multiplies the elements of in by c, writing the result to out: out[i] = c * in[i].
// out must be at least as long as in, and the call writes the len(in) first bytes of out and
// leaves the bytes past them as they were. It writes zeros with a c of 0 and copies in with a c of
// 1, and an empty in writes nothing.
func (l LowLevel) GalMulSlice(c byte, in, out []byte) {
	if len(out) < len(in) {
		galMulShortOutput("GalMulSlice", in, out)
	}
	k := l.gf256Kernel()
	if k == nil {
		k = l.resolveKernel()
	}
	galMulBytes(c, in, out[:len(in)], k)
}

// GalMulSliceXor multiplies the elements of in by c and adds the product into out:
// out[i] ^= c * in[i]. out must be at least as long as in, and the call reads and writes the
// len(in) first bytes of out and leaves the bytes past them as they were. A c of 0 changes
// nothing, a c of 1 XORs the two slices together, and an empty in changes nothing.
func (l LowLevel) GalMulSliceXor(c byte, in, out []byte) {
	if len(out) < len(in) {
		galMulShortOutput("GalMulSliceXor", in, out)
	}
	k := l.gf256Kernel()
	if k == nil {
		k = l.resolveKernel()
	}
	galMulBytesXor(c, in, out[:len(in)], k, l.isaOff())
}

// galMulShortOutput reports that the output of a low level call holds fewer bytes than its input. That
// mistake is the one mistake a caller of the two calls can make that reaches past the bytes of the
// other call. The call that reaches galMulShortOutput never returns.
func galMulShortOutput(call string, in, out []byte) {
	panic(fmt.Sprintf("reedsolomon: %s: len(out)=%d, must be >= len(in)=%d", call, len(out), len(in)))
}

// Inv returns the multiplicative inverse of e in GF(2^8), which is the element that gives 1 when
// multiplied with e. Do not call it with 0, which has no inverse and which the table answers 0.
func Inv(e byte) byte {
	return invTable[e]
}

// lowLevelKernelName is the name of the code that a low level call multiplies with where no option took
// an instruction set away. A value built without options runs that code.
func lowLevelKernelName() string {
	return lowLevelKernelNameOf(0)
}

// galMulBytes multiplies the bytes of in by c into out, which holds the same count of bytes. It writes
// every byte of out and reads none of them. k is the generated kernel of the shape 1x1 that the value of
// the call runs, which [LowLevel.WithOptions] found, or nil where the call multiplies every byte by table.
func galMulBytes(c byte, in, out []byte, k *lowLevelKernel) {
	if len(in) == 0 {
		return
	}
	if c == 1 {
		copy(out, in)
		return
	}
	if c == 0 {
		// The product of every byte and 0 is 0, which is what clearing the bytes writes.
		clear(out)
		return
	}
	if done := lowLevelGf256Code(k, c, in, out, false); done > 0 {
		if done == len(in) {
			// The kernel covered every byte, so no byte is left for the table loop, which would
			// read the table of the coefficient for nothing.
			return
		}
		in, out = in[done:], out[done:]
	}
	galMulTable(c, in, out)
}

// galMulBytesXor multiplies the bytes of in by c and adds the product into the bytes of out, which
// holds the same count of bytes. Where k holds the build of the kernel of the shape 1x1 that binary
// XORs into its output, that kernel codes the whole iterations of its block loop. The portable loops do
// the rest. The portable loops read out where they write. off is the set of instruction sets the options
// of the value took away. off chooses the kernel of the XOR family that a coefficient of 1 adds with.
func galMulBytesXor(c byte, in, out []byte, k *lowLevelKernel, off isaMask) {
	if len(in) == 0 || c == 0 {
		// Adding the product of a byte and 0 into a byte leaves that byte alone.
		return
	}
	if c == 1 {
		// The product of every byte and 1 is that byte itself, so the multiply of that coefficient is
		// the binary XOR of the two slices. The kernel of the family that off leaves standing adds the
		// XOR over its whole groups. A value built without options takes off of nothing and therefore
		// the fastest kernel of the CPU.
		xorSlices(xorKernelOf(off), out, in)
		return
	}
	if done := lowLevelGf256Code(k, c, in, out, true); done > 0 {
		if done == len(in) {
			// The kernel covered every byte, so no byte is left for the table loop, which would
			// read the table of the coefficient for nothing.
			return
		}
		in, out = in[done:], out[done:]
	}
	galMulTableXor(c, in, out)
}

// galMulWord is the product of the eight bytes of w and the coefficient whose two-byte table is t. One
// read of t answers the pair of bytes of one quarter of w. The read holds the two products of that pair
// in its own two bytes, so four reads answer the whole word.
func galMulWord(t *lowLevelMul16, w uint64) uint64 {
	var p uint64
	p |= uint64(t[w&0xffff])
	p |= uint64(t[(w>>16)&0xffff]) << 16
	p |= uint64(t[(w>>32)&0xffff]) << 32
	p |= uint64(t[(w>>48)&0xffff]) << 48
	return p
}

// galMulTable multiplies the bytes of in by c into out with the table of the coefficient, where
// both slices hold the same count of bytes.
//
// The loop takes eight bytes at a time: one read of in, one table read per two bytes and one write
// per group of eight. Four reads answer eight bytes, half the memory operations that a read per byte
// costs. The table answers a pair of bytes outright, because the table holds the two products of a
// pair a byte of the result apart.
func galMulTable(c byte, in, out []byte) {
	t := lowLevelMul16For(c)
	t8 := &mulTable[c]
	n := len(in)
	i := 0
	for ; i+8 <= n; i += 8 {
		p := galMulWord(t, binary.LittleEndian.Uint64(in[i:]))
		binary.LittleEndian.PutUint64(out[i:], p)
	}
	for ; i < n; i++ {
		out[i] = t8[in[i]]
	}
}

// galMulTableXor multiplies the bytes of in by c and adds the product into the bytes of out with the
// table of the coefficient. Both slices hold the same count of bytes. galMulTableXor reads what
// galMulTable reads and one word of out per group of eight. That word holds the eight bytes the call
// adds to.
func galMulTableXor(c byte, in, out []byte) {
	t := lowLevelMul16For(c)
	t8 := &mulTable[c]
	n := len(in)
	i := 0
	for ; i+8 <= n; i += 8 {
		p := galMulWord(t, binary.LittleEndian.Uint64(in[i:]))
		binary.LittleEndian.PutUint64(out[i:], binary.LittleEndian.Uint64(out[i:])^p)
	}
	for ; i < n; i++ {
		out[i] ^= t8[in[i]]
	}
}

// lowLevelMul16 is the two-byte form of the table of one coefficient. Index x answers the pair of input
// bytes whose low byte is x and whose high byte is x above 256. The answer holds the product of the low
// byte in its low byte and the product of the high byte in its high byte. One read of the table is the
// product of two bytes and the answer of two bytes of out.
type lowLevelMul16 [1 << 16]uint16

// lowLevelMul16Table[c] is the two-byte table of the coefficient c, and nil while no call has asked
// for it.
var lowLevelMul16Table [fieldSize]atomic.Pointer[lowLevelMul16]

// lowLevelMul16For returns the two-byte table of c.
//
// The table is 128 KiB, a quarter of a megabyte of reads per coefficient that no call needs twice. The
// package therefore builds the table when a coefficient is first multiplied, not at package start. At
// package start the field tables that the build reads are not filled yet. Two calls of the same new
// coefficient may both build the table, and the call that arrives second has its own table thrown away.
// The discarded table costs one build and no correctness, because every table of one coefficient reads
// the same bytes of the field table.
func lowLevelMul16For(c byte) *lowLevelMul16 {
	if t := lowLevelMul16Table[c].Load(); t != nil {
		return t
	}
	t := new(lowLevelMul16)
	row := &mulTable[c]
	// The high byte of an index names the high input byte, so the product of that byte changes once per
	// 256 entries. The outer loop carries that product, and the inner loop runs the low byte through the
	// field.
	for high := 0; high < fieldSize; high++ {
		hi := uint16(row[high]) << 8
		for low := 0; low < fieldSize; low++ {
			t[high<<8|low] = hi | uint16(row[low])
		}
	}
	lowLevelMul16Table[c].CompareAndSwap(nil, t)
	return t
}
