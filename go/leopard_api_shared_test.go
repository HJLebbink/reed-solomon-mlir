// The answers of upstream to the options of the Leopard codecs, to [WorkAllocator] and to the calls in GF(2^16). The
// Rust tests read the same record. record_shared_test.go explains the record tests.

package reedsolomon

import (
	"flag"
	"fmt"
	"testing"
)

var leoAPIOut = flag.String("leopard-api", "",
	"the path of the Leopard API record file to write")

const leoAPIMagic = "LEOAPI01"

const (
	leoKindRoute byte = iota + 1
	leoKindEncode
	leoKindReconstruct
	leoKindWork
	leoKindGF16Mul
	leoKindGF16Slice
	leoKindGF16Slice8
)

var leoKindNames = []string{
	leoKindRoute: "New", leoKindEncode: "Encode", leoKindReconstruct: "Reconstruct",
	leoKindWork: "WorkAllocator", leoKindGF16Mul: "GF16Mul",
	leoKindGF16Slice: "GF16MulSliceXor", leoKindGF16Slice8: "GF16MulSliceXor8",
}

const (
	leoFieldNum byte = iota + 1
	leoFieldBytes
	leoFieldDigest
)

// leoAPIField is a number or bytes. The file has a tag in front of each field.
type leoAPIField struct {
	num     uint64
	bytes   []byte
	isBytes bool
}

func leoAPINum(v int) leoAPIField { return leoAPIField{num: uint64(v)} }

func leoAPIBytes(p []byte) leoAPIField { return leoAPIField{bytes: p, isBytes: true} }

// The text is part of the record, because it alone says how a [WorkAllocator] broke its contract.
func leoAPIErr(err error) []leoAPIField {
	return []leoAPIField{leoAPINum(recordErrCode(recordErrs, err)), leoAPIBytes([]byte(errMessage(err)))}
}

// A script is a list of Leopard options for New.
const (
	leoOptGF16On byte = iota + 1
	leoOptGF16Off
	leoOptGF8On
	leoOptGF8Off
)

// No option, each option, and each pair of options in both orders. The pairs show that the last one wins.
var leoAPIScripts = func() [][]byte {
	ops := []byte{leoOptGF16On, leoOptGF16Off, leoOptGF8On, leoOptGF8Off}
	scripts := [][]byte{{}}
	for _, first := range ops {
		scripts = append(scripts, []byte{first})
	}
	for _, first := range ops {
		for _, second := range ops {
			scripts = append(scripts, []byte{first, second})
		}
	}
	return scripts
}()

// Shapes on both sides of 256 shards, without parity, and beyond what any codec takes.
var leoAPIRouteShapes = append([][2]int{
	{0, 1}, {-1, 1}, {1, -1}, {1, 1}, {1, 0}, {12, 0}, {12, 4},
	{255, 1}, {256, 0}, {256, 1}, {257, 0}, {257, 1}, {128, 128},
	{200, 56}, {256, 128}, {300, 4}, {1000, 4}, {300, 100},
	{32768, 32768}, {32769, 32767}, {65535, 1}, {65536, 1}, {1, 65535}, {65536, 0},
}, leoAPIWideShapes[:]...)

// leoAPIIntBits is 32 or 64.
const leoAPIIntBits = 32 << (^uint(0) >> 63)

// These counts need an int of 64 bits. The test does not run with one of 32, but it has to compile.
var leoAPIWideShapes = [...][2]int{
	{(1 << 40) * (leoAPIIntBits / 64), (1 << 40) * (leoAPIIntBits / 64)},
	{(1<<63 - 8) * (leoAPIIntBits / 64), 8},
}

type leoAPIBlockCase struct {
	data, parity, size int
	script             []byte
}

// Four of the shard lengths are no multiple of 64, which only the matrix codec takes.
var leoAPIBlockCases = []leoAPIBlockCase{
	{data: 5, parity: 3, size: 4096},
	{data: 12, parity: 4, size: 4096},
	{data: 12, parity: 4, size: 87384},
	{data: 12, parity: 4, size: 100},
	{data: 12, parity: 4, size: 4096, script: []byte{leoOptGF16On}},
	{data: 12, parity: 4, size: 100, script: []byte{leoOptGF16On}},
	{data: 300, parity: 28, size: 4096},
	{data: 300, parity: 28, size: 128},
	{data: 12, parity: 4, size: 4096, script: []byte{leoOptGF8On}},
	{data: 12, parity: 4, size: 100, script: []byte{leoOptGF8On}},
	{data: 60, parity: 20, size: 4096, script: []byte{leoOptGF8On}},
}

// What is wrong with the buffers of the allocator.
const (
	leoWorkHonest byte = iota
	leoWorkShortBuffer
	leoWorkShortList
	leoWorkNoBuffers
)

type leoAPIWorkCase struct {
	data, parity, size int
	script             []byte
	breakKind          byte
	rebuild            bool
}

// The error names the count of buffers. Both packages ask for the same count only in Reconstruct, so that is the call
// with a wrong count.
var leoAPIWorkCases = []leoAPIWorkCase{
	{data: 12, parity: 4, size: 4096, script: []byte{leoOptGF16On}},
	{data: 12, parity: 4, size: 4096, script: []byte{leoOptGF16On}, rebuild: true},
	{data: 12, parity: 4, size: 4096, script: []byte{leoOptGF16On}, breakKind: leoWorkShortBuffer},
	{data: 12, parity: 4, size: 4096, script: []byte{leoOptGF16On}, breakKind: leoWorkShortBuffer, rebuild: true},
	{data: 12, parity: 4, size: 4096, script: []byte{leoOptGF16On}, breakKind: leoWorkShortList, rebuild: true},
	{data: 12, parity: 4, size: 4096, script: []byte{leoOptGF16On}, breakKind: leoWorkNoBuffers, rebuild: true},
	{data: 12, parity: 4, size: 4096, script: []byte{leoOptGF8On}},
	{data: 12, parity: 4, size: 4096, script: []byte{leoOptGF8On}, rebuild: true},
	{data: 12, parity: 4, size: 4096, script: []byte{leoOptGF8On}, breakKind: leoWorkShortBuffer},
	{data: 12, parity: 4, size: 4096, script: []byte{leoOptGF8On}, breakKind: leoWorkShortBuffer, rebuild: true},
	{data: 12, parity: 4, size: 4096, script: []byte{leoOptGF8On}, breakKind: leoWorkShortList, rebuild: true},
	{data: 12, parity: 4, size: 4096, script: []byte{leoOptGF8On}, breakKind: leoWorkNoBuffers, rebuild: true},
}

// 0, 1, the polynomial of the field, and others.
var leoAPIGF16Pairs = func() [][2]uint16 {
	pairs := [][2]uint16{{0, 0}, {0, 1}, {1, 1}, {1, 0xacef}, {0xffff, 0xffff}, {0x2d, 0x2d},
		{0x8000, 0x8000}, {0x0001, 0xffff}, {0xacef, 0x1234}, {0xdead, 0xbeef}, {0x2d, 0x8000}}
	r := splitmix{state: 0x5eed}
	for len(pairs) < 96 {
		pairs = append(pairs, [2]uint16{uint16(r.next()), uint16(r.next())})
	}
	return pairs
}()

var leoAPIBlockSizes = []int{64, 192, 4096}

type leoAPISliceCase struct {
	scalar uint16
	size   int
	outLen int
}

// Scalars and lengths, two of which are a panic. An outLen of 0 stands for the length of in.
var leoAPISliceCases = func() []leoAPISliceCase {
	cases := []leoAPISliceCase{
		{scalar: 0, size: 64},
		{scalar: 1, size: 64},
		{scalar: 2, size: 64},
		{scalar: 0x2d, size: 192},
		{scalar: 0xffff, size: 4096},
		{scalar: 0xacef, size: 4096},
		{scalar: 3, size: 63},
		{scalar: 3, size: 64, outLen: 32},
		{scalar: 3, size: 64, outLen: 128},
		{scalar: 0, size: 63},
	}
	r := splitmix{state: 0x16c0fe}
	for len(cases) < 24 {
		size := leoAPIBlockSizes[len(cases)%len(leoAPIBlockSizes)]
		cases = append(cases, leoAPISliceCase{scalar: uint16(r.next()), size: size})
	}
	return cases
}()

type leoAPISlice8Case struct {
	size    int
	scalars [8]uint16
	badOut  int
	badLen  int
}

// Some scalars are 0. Two cases have a destination of the wrong length, and one an input that is no multiple of 64.
var leoAPISlice8Cases = func() []leoAPISlice8Case {
	var cases []leoAPISlice8Case
	r := splitmix{state: 0x8ea7}
	for i := range 6 {
		c := leoAPISlice8Case{size: leoAPIBlockSizes[i%len(leoAPIBlockSizes)], badOut: -1}
		for k := range c.scalars {
			c.scalars[k] = uint16(r.next())
		}
		c.scalars[2] = 0
		if i == 4 {
			c.scalars[5] = 0
		}
		cases = append(cases, c)
	}
	cases[1].badOut = 3
	cases[1].badLen = 63
	cases[3].badOut = 0
	cases[3].badLen = 128
	cases[4].size = 60
	return cases
}()

type leoAPICase struct {
	kind byte
	i    int
	j    int
}

func (c leoAPICase) name() string {
	name := leoKindNames[c.kind]
	switch c.kind {
	case leoKindRoute:
		return fmt.Sprintf("%s shape %dx%d script %v", name,
			leoAPIRouteShapes[c.i][0], leoAPIRouteShapes[c.i][1], leoAPIScripts[c.j])
	case leoKindEncode, leoKindReconstruct:
		b := leoAPIBlockCases[c.i]
		return fmt.Sprintf("%s shape %dx%d size %d script %v", name, b.data, b.parity, b.size, b.script)
	case leoKindWork:
		w := leoAPIWorkCases[c.i]
		return fmt.Sprintf("%s shape %dx%d size %d script %v break %d rebuild %t", name,
			w.data, w.parity, w.size, w.script, w.breakKind, w.rebuild)
	case leoKindGF16Mul:
		return fmt.Sprintf("%s 0x%04x by 0x%04x", name, leoAPIGF16Pairs[c.i][0], leoAPIGF16Pairs[c.i][1])
	case leoKindGF16Slice:
		return fmt.Sprintf("%s scalar 0x%04x size %d outLen %d", name,
			leoAPISliceCases[c.i].scalar, leoAPISliceCases[c.i].size, leoAPISliceCases[c.i].outLen)
	case leoKindGF16Slice8:
		return fmt.Sprintf("%s scalars %v size %d badOut %d", name,
			leoAPISlice8Cases[c.i].scalars, leoAPISlice8Cases[c.i].size, leoAPISlice8Cases[c.i].badOut)
	}
	return fmt.Sprintf("%s case %d/%d", name, c.i, c.j)
}

func leoAPICases() []leoAPICase {
	var cases []leoAPICase
	add := func(count int, kinds ...byte) {
		for i := range count {
			for _, kind := range kinds {
				cases = append(cases, leoAPICase{kind: kind, i: i})
			}
		}
	}
	for i := range leoAPIRouteShapes {
		for j := range leoAPIScripts {
			cases = append(cases, leoAPICase{kind: leoKindRoute, i: i, j: j})
		}
	}
	add(len(leoAPIBlockCases), leoKindEncode, leoKindReconstruct)
	add(len(leoAPIWorkCases), leoKindWork)
	add(len(leoAPIGF16Pairs), leoKindGF16Mul)
	add(len(leoAPISliceCases), leoKindGF16Slice)
	add(len(leoAPISlice8Cases), leoKindGF16Slice8)
	return cases
}

func leoAPIRun(c leoAPICase) ([]leoAPIField, error) {
	switch c.kind {
	case leoKindRoute:
		return leoAPIRunRoute(c)
	case leoKindEncode:
		return leoAPIRunBlock(c.i, false)
	case leoKindReconstruct:
		return leoAPIRunBlock(c.i, true)
	case leoKindWork:
		return leoAPIRunWork(c.i)
	case leoKindGF16Mul:
		return leoAPIRunGF16Mul(c.i), nil
	case leoKindGF16Slice:
		return leoAPIRunSlice(c.i), nil
	case leoKindGF16Slice8:
		return leoAPIRunSlice8(c.i), nil
	}
	panic(fmt.Sprintf("no record kind %d", c.kind))
}

func leoAPIOpts(script []byte, alloc WorkAllocator) []Option {
	var opts []Option
	for _, op := range script {
		switch op {
		case leoOptGF16On:
			opts = append(opts, WithLeopardGF16(true))
		case leoOptGF16Off:
			opts = append(opts, WithLeopardGF16(false))
		case leoOptGF8On:
			opts = append(opts, WithLeopardGF(true))
		case leoOptGF8Off:
			opts = append(opts, WithLeopardGF(false))
		}
	}
	if alloc != nil {
		opts = append(opts, WithWorkAllocator(alloc))
	}
	return opts
}

// The two packages do not have these methods in the same interface.
type leoAPIShaper interface {
	DataShards() int
	ParityShards() int
	TotalShards() int
	ShardSizeMultiple() int
}

// A New that fails leaves the last four fields at 0.
func leoAPIRunRoute(c leoAPICase) ([]leoAPIField, error) {
	shape := leoAPIRouteShapes[c.i]
	enc, err := New(shape[0], shape[1], leoAPIOpts(leoAPIScripts[c.j], nil)...)
	fields := leoAPIErr(err)
	if err != nil || enc == nil {
		return append(fields, leoAPINum(0), leoAPINum(0), leoAPINum(0), leoAPINum(0)), err
	}
	multiple := 0
	data, parity, total := 0, 0, 0
	if shaper, ok := enc.(leoAPIShaper); ok {
		data, parity, total = shaper.DataShards(), shaper.ParityShards(), shaper.TotalShards()
		multiple = shaper.ShardSizeMultiple()
	}
	return append(fields, leoAPINum(data), leoAPINum(parity), leoAPINum(total),
		leoAPINum(multiple)), nil
}

// leoAPIBlock allocates with AllocAligned where the length is a multiple of 64.
func leoAPIBlock(b leoAPIBlockCase) [][]byte {
	shards := make([][]byte, b.data+b.parity)
	if b.size%64 == 0 {
		shards = AllocAligned(b.data+b.parity, b.size)
	} else {
		for i := range shards {
			shards[i] = make([]byte, b.size)
		}
	}
	for i := range b.data {
		seed := uint64(b.data)*40503 + uint64(b.parity)*7919 + uint64(b.size)*131 + uint64(i)*31
		leoAPIFill(seed|1, shards[i])
	}
	return shards
}

// leoAPILost loses a data shard, so that the call has to rebuild data, and up to two parity shards.
func leoAPILost(b leoAPIBlockCase) []int {
	if b.parity <= 1 {
		return []int{0}
	}
	lost := []int{1 % b.data, b.data + b.parity - 1}
	if b.parity > 2 {
		lost = append(lost, b.data)
	}
	return lost
}

func leoAPIRunBlock(i int, rebuild bool) ([]leoAPIField, error) {
	return leoAPIRunBlockCase(leoAPIBlockCases[i], rebuild, nil, true)
}

// leoAPIRunWork records the shards only when the allocator keeps its contract. After an error, their bytes do not
// matter.
func leoAPIRunWork(i int) ([]leoAPIField, error) {
	w := leoAPIWorkCases[i]
	b := leoAPIBlockCase{data: w.data, parity: w.parity, size: w.size, script: w.script}
	alloc := &leoAPIAllocator{breakKind: w.breakKind}
	return leoAPIRunBlockCase(b, w.rebuild, alloc, w.breakKind == leoWorkHonest)
}

// leoAPIRunBlockCase returns the code and the text of the error of New, then those of the call, then the count of
// shards and their bytes. The count is 0 after an error.
func leoAPIRunBlockCase(b leoAPIBlockCase, rebuild bool, alloc WorkAllocator, keepBytes bool) ([]leoAPIField, error) {
	enc, err := New(b.data, b.parity, leoAPIOpts(b.script, alloc)...)
	fields := leoAPIErr(err)
	if err != nil {
		return append(fields, leoAPINum(0), leoAPIBytes(nil), leoAPINum(0)), err
	}
	shards := leoAPIBlock(b)
	if rebuild {
		for _, shard := range leoAPILost(b) {
			shards[shard] = nil
		}
		err = enc.Reconstruct(shards)
	} else {
		err = enc.Encode(shards)
	}
	fields = append(fields, leoAPIErr(err)...)
	if err != nil || !keepBytes {
		return append(fields, leoAPINum(0)), err
	}
	fields = append(fields, leoAPINum(len(shards)))
	for _, shard := range shards {
		fields = append(fields, leoAPINum(len(shard)), leoAPIBytes(shard))
	}
	return fields, err
}

func leoAPIRunGF16Mul(i int) []leoAPIField {
	var l LowLevel
	a, b := leoAPIGF16Pairs[i][0], leoAPIGF16Pairs[i][1]
	return []leoAPIField{leoAPINum(int(a)), leoAPINum(int(b)), leoAPINum(int(l.GF16Mul(a, b)))}
}

// leoAPIRunSlice records the arguments, the text of a panic and the bytes of out. One of the last two is empty.
func leoAPIRunSlice(i int) []leoAPIField {
	var l LowLevel
	k := leoAPISliceCases[i]
	in := make([]byte, k.size)
	leoAPIFill(uint64(k.scalar)*131+uint64(k.size)|1, in)
	outLen := k.outLen
	if outLen == 0 {
		outLen = k.size
	}
	out := make([]byte, outLen)
	leoAPIFill(uint64(k.size)*17+13, out)
	fields := []leoAPIField{leoAPINum(int(k.scalar)), leoAPINum(k.size), leoAPINum(k.outLen)}
	if msg := panicMessage(func() { l.GF16MulSliceXor(k.scalar, in, out) }); msg != "" {
		return append(fields, leoAPIBytes([]byte(msg)), leoAPIBytes(nil))
	}
	return append(fields, leoAPIBytes(nil), leoAPIBytes(out))
}

func leoAPIRunSlice8(i int) []leoAPIField {
	var l LowLevel
	k := leoAPISlice8Cases[i]
	in := make([]byte, k.size)
	leoAPIFill(uint64(k.size)*977+uint64(k.badOut)|1, in)
	var outs [8][]byte
	for j := range outs {
		outs[j] = make([]byte, k.size)
		if j == k.badOut {
			outs[j] = make([]byte, k.badLen)
		}
		leoAPIFill(uint64(k.size)*31+uint64(j)+7, outs[j])
	}
	fields := make([]leoAPIField, 0, 20)
	for _, scalar := range k.scalars {
		fields = append(fields, leoAPINum(int(scalar)))
	}
	fields = append(fields, leoAPINum(k.size), leoAPINum(k.badOut))
	if msg := panicMessage(func() { l.GF16MulSliceXor8(&k.scalars, in, &outs) }); msg != "" {
		fields = append(fields, leoAPIBytes([]byte(msg)))
		for range outs {
			fields = append(fields, leoAPIBytes(nil))
		}
		return fields
	}
	fields = append(fields, leoAPIBytes(nil))
	for _, out := range outs {
		fields = append(fields, leoAPIBytes(out))
	}
	return fields
}

// leoAPIAllocator breaks the contract of [WorkAllocator] in the way that the case says.
type leoAPIAllocator struct {
	breakKind byte
	stash     [][][]byte
}

func (a *leoAPIAllocator) Get(n, size int) [][]byte {
	switch a.breakKind {
	case leoWorkNoBuffers:
		return nil
	case leoWorkShortList:
		n--
	}
	var work [][]byte
	if len(a.stash) > 0 && cap(a.stash[0]) >= n {
		work = a.stash[0][:n]
		a.stash = a.stash[1:]
	} else {
		work = make([][]byte, n)
	}
	for i := range work {
		if cap(work[i]) >= size && a.breakKind != leoWorkShortBuffer {
			work[i] = work[i][:size]
			continue
		}
		buf := AllocAligned(1, size)[0]
		if a.breakKind == leoWorkShortBuffer && i == 2 {
			buf = buf[:size-1]
		}
		work[i] = buf
	}
	return work
}

func (a *leoAPIAllocator) Put(work [][]byte) {
	if len(a.stash) < 4 {
		a.stash = append(a.stash, work)
	}
}

func leoAPIFill(seed uint64, p []byte) {
	r := splitmix{state: seed}
	for i := range p {
		p[i] = byte(r.next() >> 24)
	}
}

func TestLeopardAPIRecords(t *testing.T) {
	if leoAPIIntBits < 64 {
		t.Skip("an int of this build cannot hold the shard counts of every record")
	}
	w := &recordWriter{}
	w.bytes([]byte(leoAPIMagic))
	for _, c := range leoAPICases() {
		fields, err := leoAPIRun(c)
		w.begin(c.name())
		w.u8(c.kind)
		w.u32(c.i)
		w.u32(c.j)
		w.u32(len(fields))
		for _, f := range fields {
			leoAPIWriteField(w, f)
		}
		w.count(leoKindNames[c.kind])
		w.count("error: " + recordErrName(recordErrs, recordErrCode(recordErrs, err)))
	}
	w.finish(t, *leoAPIOut, "testdata/leopard_api.bin")
}

func leoAPIWriteField(w *recordWriter, f leoAPIField) {
	switch {
	case !f.isBytes:
		w.u8(leoFieldNum)
		w.u64(f.num)
	case len(f.bytes) <= recordInlineLimit:
		w.u8(leoFieldBytes)
		w.u32(len(f.bytes))
		w.bytes(f.bytes)
	default:
		w.u8(leoFieldDigest)
		w.bytes(recordDigest(f.bytes))
	}
}
