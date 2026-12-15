// The shared half of the Leopard API comparison: the tables of cases, the generator that draws
// their bytes, and the calls that answer the fields of a record. Two tests compile this file: the
// replay test in leopard_api_replay_test.go and the writer in testdata/leopard_api_writer_test.go.
// The writer runs inside a copy of the upstream package and records what that package answers. The
// replay rebuilds the same calls in this package and compares the answers. Every case names its
// inputs by the tables and the generator below, so the record file holds only the answers.
//
// The writer copies this file into the upstream package, so the file uses only the exported API and
// names that upstream does not use.

package reedsolomon

import (
	"crypto/sha256"
	"errors"
	"flag"
	"fmt"
)

// leoAPIOut is the path of the record file: the file that the writer half writes and the replay half
// reads when it is named. A plain go test leaves it empty, and the replay then takes the file committed
// next to it.
var leoAPIOut = flag.String("leopard-api", "",
	"the path of the Leopard API record file, which the writer writes and the replay reads")

// leoAPIMagic starts the record file, so that a reader can tell it from any other file.
const leoAPIMagic = "LEOAPI01"

// leoAPIInlineLimit is the largest run of bytes the file stores whole. It stores a longer run as its
// SHA-256 digest, which keeps the committed file small next to the bytes of whole blocks.
const leoAPIInlineLimit = 512

// The kinds of record the file holds, in the order the sweep below walks them.
const (
	leoKindRoute byte = iota + 1
	leoKindEncode
	leoKindReconstruct
	leoKindWork
	leoKindGF16Mul
	leoKindGF16Slice
	leoKindGF16Slice8
)

// leoKindNames names every kind for a failure message.
var leoKindNames = []string{
	leoKindRoute: "New", leoKindEncode: "Encode", leoKindReconstruct: "Reconstruct",
	leoKindWork: "WorkAllocator", leoKindGF16Mul: "GF16Mul",
	leoKindGF16Slice: "GF16MulSliceXor", leoKindGF16Slice8: "GF16MulSliceXor8",
}

// The tags of a stored field. A field is one answer of one record: a number, or a run of bytes, whole
// or as its digest.
const (
	leoFieldNum byte = iota + 1
	leoFieldBytes
	leoFieldDigest
)

// leoAPIField is one answer of a record: a number, or the run of bytes that isBytes names. The file
// stores the tag of a field above the field. A record therefore says what its fields are, and a reader
// never has to guess the layout from the kind.
type leoAPIField struct {
	num     uint64
	bytes   []byte
	isBytes bool
}

// leoAPINum is a field that holds a number.
func leoAPINum(v int) leoAPIField { return leoAPIField{num: uint64(v)} }

// leoAPIBytes is a field that holds a run of bytes, which may be empty. A run longer than the inline
// limit goes into the file as its digest, under the tag of one.
func leoAPIBytes(p []byte) leoAPIField { return leoAPIField{bytes: p, isBytes: true} }

// leoAPIErrs is the error table of the records: index 0 is no error, and every other entry is an error
// variable of the package that a call may answer with. A record stores the index, and the replay
// compares with errors.Is, so a joined error is found by its sentinel. An error that the table does not
// name is stored as its message, under leoAPIErrOther.
var leoAPIErrs = []error{
	nil,
	ErrTooFewShards,
	ErrShardNoData,
	ErrShardSize,
	ErrInvalidShardSize,
	ErrInvShardNum,
	ErrMaxShardNum,
	ErrNotSupported,
	ErrInvalidInput,
	ErrShortData,
	ErrReconstructRequired,
	ErrReconstructMismatch,
	ErrInvShardCombo,
}

// leoAPIErrOther is the code of an error that is none of the errors above, whose message the record
// then carries.
const leoAPIErrOther = 255

// leoAPIErrCode is the code of an error: its index in the error table, or leoAPIErrOther for an error
// the table does not name.
func leoAPIErrCode(err error) int {
	if err == nil {
		return 0
	}
	for i, want := range leoAPIErrs {
		if want != nil && errors.Is(err, want) {
			return i
		}
	}
	return leoAPIErrOther
}

// leoAPIErrText is the message of an error. The message pins a call that joins its own words to a
// sentinel of the package. No single code of the table says which contract a [WorkAllocator] broke,
// nor which matrix of a shape that cannot be inverted the call gave up on. A record carries the
// message of every error, and an empty run where the call answered none.
func leoAPIErrText(err error) []byte {
	if err == nil {
		return nil
	}
	return []byte(err.Error())
}

// The option scripts of the records: one op per call that a case hands New.
const (
	leoOptGF16On byte = iota + 1
	leoOptGF16Off
	leoOptGF8On
	leoOptGF8Off
)

// leoAPIScripts are the option scripts of the records: the empty script, one script per op, and one
// script per ordered pair of two ops. The scripts pin down which of the two Leopard options decides
// when a caller hands both. The scripts pin down what an option that turns one of them off answers
// for.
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

// leoAPIRouteShapes are the shard counts of the route records. The list holds the counts of the two
// fields of the two Leopard codecs and the counts on both sides of 256. The list holds the shapes
// without a parity shard and the counts that no codec takes. The shapes of leoAPIWideShapes come last.
var leoAPIRouteShapes = append([][2]int{
	{0, 1}, {-1, 1}, {1, -1}, {1, 1}, {1, 0}, {12, 0}, {12, 4},
	{255, 1}, {256, 0}, {256, 1}, {257, 0}, {257, 1}, {128, 128},
	{200, 56}, {256, 128}, {300, 4}, {1000, 4}, {300, 100},
	{32768, 32768}, {32769, 32767}, {65535, 1}, {65536, 1}, {1, 65535}, {65536, 0},
}, leoAPIWideShapes[:]...)

// leoAPIIntBits is the width of an int on this build: 64, or 32 on a 32-bit architecture.
const leoAPIIntBits = 32 << (^uint(0) >> 63)

// leoAPIWideShapes are the route shapes whose counts only an int of 64 bits holds. On a build whose int
// has 32 bits, their counts are 0 and the replay skips their records, so the test still compiles there.
var leoAPIWideShapes = [...][2]int{
	{(1 << 40) * (leoAPIIntBits / 64), (1 << 40) * (leoAPIIntBits / 64)},
	{(1<<63 - 8) * (leoAPIIntBits / 64), 8},
}

// leoAPIBlockCase names one block: a shape, a shard length, and the option script that reaches the
// codec that is to code it.
type leoAPIBlockCase struct {
	data, parity, size int
	script             []byte
}

// leoAPIBlockCases are the blocks of the Encode and Reconstruct records. The sizes are a whole count of
// the units both Leopard codecs deal in. Four cases name a shard length that is not such a count, and
// only the matrix codec codes those.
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

// The ways the WorkAllocator of a work record can break the contract of that interface.
const (
	leoWorkHonest byte = iota
	leoWorkShortBuffer
	leoWorkShortList
	leoWorkNoBuffers
)

// leoAPIWorkCase names one call of one codec with one allocator.
type leoAPIWorkCase struct {
	data, parity, size int
	script             []byte
	breakKind          byte
	rebuild            bool
}

// leoAPIWorkCases are the calls of the work allocator records. The two breaks that show up as a list of
// the wrong count are taken from a Reconstruct. The transform of a Reconstruct is as deep in both
// packages, so the count a message names is one the two packages asked for alike.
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

// leoAPIGF16Pairs are the element pairs of the GF16Mul records: the elements that answer for
// themselves, the element of the field's own reduction polynomial, and a spread of the table.
var leoAPIGF16Pairs = func() [][2]uint16 {
	pairs := [][2]uint16{{0, 0}, {0, 1}, {1, 1}, {1, 0xacef}, {0xffff, 0xffff}, {0x2d, 0x2d},
		{0x8000, 0x8000}, {0x0001, 0xffff}, {0xacef, 0x1234}, {0xdead, 0xbeef}, {0x2d, 0x8000}}
	r := leoAPIRand{state: 0x5eed}
	for len(pairs) < 96 {
		pairs = append(pairs, [2]uint16{uint16(r.next()), uint16(r.next())})
	}
	return pairs
}()

// leoAPIBlockSizes are the slice lengths of the two slice records, in bytes.
var leoAPIBlockSizes = []int{64, 192, 4096}

// leoAPISliceCase names one call of GF16MulSliceXor.
type leoAPISliceCase struct {
	scalar uint16
	size   int
	outLen int
}

// leoAPISliceCases are the calls of the GF16MulSliceXor records. The cases hold the scalars that answer
// for themselves and a spread of the field. The cases hold the two lengths the contract refuses and the
// arguments that are answered before any length is looked at. A case whose outLen is 0 hands an out as
// long as its in.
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
	r := leoAPIRand{state: 0x16c0fe}
	for len(cases) < 24 {
		size := leoAPIBlockSizes[len(cases)%len(leoAPIBlockSizes)]
		cases = append(cases, leoAPISliceCase{scalar: uint16(r.next()), size: size})
	}
	return cases
}()

// leoAPISlice8Case names one call of GF16MulSliceXor8.
type leoAPISlice8Case struct {
	size    int
	scalars [8]uint16
	badOut  int
	badLen  int
}

// leoAPISlice8Cases are the calls of the GF16MulSliceXor8 records. Eight scalars are drawn from the
// generator below. The generator overwrites the third scalar of every case with the zero element, and
// the sixth scalar of one case too. Two of the six cases hand a destination slice of another length,
// and one case hands an input that is no whole count of units.
var leoAPISlice8Cases = func() []leoAPISlice8Case {
	var cases []leoAPISlice8Case
	r := leoAPIRand{state: 0x8ea7}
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

// leoAPICase names one record: its kind and the index of its table entry.
type leoAPICase struct {
	kind byte
	i    int
	j    int
}

// name says the case in a failure message.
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

// leoAPISweep walks every record of the tables, in the order the file holds them, and calls visit for
// each. It stops when visit reports false.
func leoAPISweep(visit func(leoAPICase) bool) {
	for i := range leoAPIRouteShapes {
		for j := range leoAPIScripts {
			if !visit(leoAPICase{kind: leoKindRoute, i: i, j: j}) {
				return
			}
		}
	}
	for i := range leoAPIBlockCases {
		if !visit(leoAPICase{kind: leoKindEncode, i: i}) ||
			!visit(leoAPICase{kind: leoKindReconstruct, i: i}) {
			return
		}
	}
	for i := range leoAPIWorkCases {
		if !visit(leoAPICase{kind: leoKindWork, i: i}) {
			return
		}
	}
	for i := range leoAPIGF16Pairs {
		if !visit(leoAPICase{kind: leoKindGF16Mul, i: i}) {
			return
		}
	}
	for i := range leoAPISliceCases {
		if !visit(leoAPICase{kind: leoKindGF16Slice, i: i}) {
			return
		}
	}
	for i := range leoAPISlice8Cases {
		if !visit(leoAPICase{kind: leoKindGF16Slice8, i: i}) {
			return
		}
	}
}

// leoAPIRun makes the call of a case and answers with the fields its record carries and with the error
// of the call. The counts of the report are taken from these answers. Both halves of the comparison run
// leoAPIRun, so the inputs of a record are rebuilt rather than read.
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

// leoAPIOpts turns an option script into the options of a call, with the allocator of a work record
// last where the case has one.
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

// leoAPIShaper is the methods that name the shape of a codec and the shard length the codec accepts.
// The Encoder of one package carries these methods, and that of the other package leaves them to its
// extensions.
type leoAPIShaper interface {
	DataShards() int
	ParityShards() int
	TotalShards() int
	ShardSizeMultiple() int
}

// leoAPIRunRoute records what New answers for a pair of shard counts and an option script. The record
// holds the error the call answered with and its message, then the shard counts and the shard size
// multiple of the codec New built. Those last four fields are all 0 for a call that built no codec.
func leoAPIRunRoute(c leoAPICase) ([]leoAPIField, error) {
	shape := leoAPIRouteShapes[c.i]
	enc, err := New(shape[0], shape[1], leoAPIOpts(leoAPIScripts[c.j], nil)...)
	fields := []leoAPIField{leoAPINum(leoAPIErrCode(err)), leoAPIBytes(leoAPIErrText(err))}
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

// leoAPIBlock returns the shard list of a block case: the data shards filled from the generator and the
// parity shards empty. A shard whose length is a whole count of units comes from AllocAligned of the
// package, which is the memory a caller that asks for aligned shards is given.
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

// leoAPILost is the set of shards a Reconstruct record takes out of its block. A case with more than
// two parity shards loses one data shard and two parity shards. That shape of loss makes the call
// rebuild data bytes rather than parity alone. A case with fewer parity shards loses one data shard
// and, where it has the parity shards to spare, one parity shard too.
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

// leoAPIRunBlock codes one block, and rebuilds it as well for a record that asks for that, and records
// the bytes every shard of the block holds afterwards.
func leoAPIRunBlock(i int, rebuild bool) ([]leoAPIField, error) {
	return leoAPIRunBlockCase(leoAPIBlockCases[i], rebuild, nil, true)
}

// leoAPIRunWork codes or rebuilds one block with the allocator of the case. The allocator either keeps
// the contract of that interface or breaks it in one of the two ways the contract names. Only the case
// that keeps the contract has bytes worth recording. A broken contract is answered by its error alone,
// and the shards of such a call hold whatever the codec left behind before the codec gave up.
func leoAPIRunWork(i int) ([]leoAPIField, error) {
	w := leoAPIWorkCases[i]
	b := leoAPIBlockCase{data: w.data, parity: w.parity, size: w.size, script: w.script}
	alloc := &leoAPIAllocator{breakKind: w.breakKind}
	return leoAPIRunBlockCase(b, w.rebuild, alloc, w.breakKind == leoWorkHonest)
}

// leoAPIRunBlockCase is both block records. It builds a codec of the case through New, with the
// allocator the record names. It codes the block and rebuilds it when the record asks for that.
//
// Every record of the two kinds carries the same five answers ahead of any bytes. A reader therefore
// knows which call answered without guessing it from the count of fields. The first two answers are the
// code of the error of New and the message of that error. The next two are the code of the error of the
// Encode or Reconstruct and the message of that error. The last answer is the count of shards whose
// bytes follow. The count is 0 for a record that New refused or whose call answered an error, because
// neither has bytes that mean anything.
func leoAPIRunBlockCase(b leoAPIBlockCase, rebuild bool, alloc WorkAllocator, keepBytes bool) ([]leoAPIField, error) {
	enc, err := New(b.data, b.parity, leoAPIOpts(b.script, alloc)...)
	fields := []leoAPIField{leoAPINum(leoAPIErrCode(err)), leoAPIBytes(leoAPIErrText(err))}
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
	fields = append(fields, leoAPINum(leoAPIErrCode(err)), leoAPIBytes(leoAPIErrText(err)))
	if err != nil || !keepBytes {
		return append(fields, leoAPINum(0)), err
	}
	fields = append(fields, leoAPINum(len(shards)))
	for _, shard := range shards {
		fields = append(fields, leoAPINum(len(shard)), leoAPIBytes(shard))
	}
	return fields, err
}

// leoAPIRunGF16Mul records the product of one pair of elements.
func leoAPIRunGF16Mul(i int) []leoAPIField {
	var l LowLevel
	a, b := leoAPIGF16Pairs[i][0], leoAPIGF16Pairs[i][1]
	return []leoAPIField{leoAPINum(int(a)), leoAPINum(int(b)), leoAPINum(int(l.GF16Mul(a, b)))}
}

// leoAPIRunSlice records the bytes one accumulation leaves in its out, or the message of the panic that
// refuses the lengths it was handed. Both answers carry the same fields: the arguments, the message and
// the bytes of out. The message is empty where the call returned. The bytes of out are empty where it
// did not. A reader can tell the two answers apart without counting fields.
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
	if msg := leoAPICall(func() { l.GF16MulSliceXor(k.scalar, in, out) }); msg != "" {
		return append(fields, leoAPIBytes([]byte(msg)), leoAPIBytes(nil))
	}
	return append(fields, leoAPIBytes(nil), leoAPIBytes(out))
}

// leoAPIRunSlice8 records the bytes the eight fused accumulations leave in their slices, or the message
// of the panic that refuses the lengths it was handed.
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
	if msg := leoAPICall(func() { l.GF16MulSliceXor8(&k.scalars, in, &outs) }); msg != "" {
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

// leoAPICall runs one low level call and returns the message of the panic that it raises, or the empty
// string where the call returns.
func leoAPICall(f func()) (msg string) {
	defer func() {
		if r := recover(); r != nil {
			msg = fmt.Sprint(r)
		}
	}()
	f()
	return ""
}

// leoAPIAllocator is the WorkAllocator of the work records. It hands out buffers of the width a call
// asked for and breaks the contract of the interface in the one way the case names.
type leoAPIAllocator struct {
	breakKind byte
	stash     [][][]byte
}

// Get answers with the buffers of a call, or with the list that breaks the contract of the interface.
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

// Put keeps the buffers of a finished call for the next one that asks for them.
func (a *leoAPIAllocator) Put(work [][]byte) {
	if len(a.stash) < 4 {
		a.stash = append(a.stash, work)
	}
}

// leoAPIRand is splitmix64, the generator that draws the bytes and the elements of the records.
type leoAPIRand struct{ state uint64 }

func (r *leoAPIRand) next() uint64 {
	r.state += 0x9e3779b97f4a7c15
	z := r.state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

// leoAPIFill draws the bytes of one input, from a seed that every call of one case repeats.
func leoAPIFill(seed uint64, p []byte) {
	r := leoAPIRand{state: seed}
	for i := range p {
		p[i] = byte(r.next() >> 24)
	}
}

// leoAPIErrName names an error code of a record for a report.
func leoAPIErrName(code int) string {
	if code == 0 {
		return "no error"
	}
	if code == leoAPIErrOther {
		return "an error the table does not name"
	}
	if code < len(leoAPIErrs) && leoAPIErrs[code] != nil {
		return leoAPIErrs[code].Error()
	}
	return "an unknown code"
}

// leoAPIErrCodes is the error codes of a count map, sorted.
func leoAPIErrCodes(perErr map[int]int) []int {
	codes := make([]int, 0, len(perErr))
	for code := range perErr {
		codes = append(codes, code)
	}
	for i := 1; i < len(codes); i++ {
		for j := i; j > 0 && codes[j] < codes[j-1]; j-- {
			codes[j], codes[j-1] = codes[j-1], codes[j]
		}
	}
	return codes
}

// leoAPIDigest is the SHA-256 digest of a run of bytes, which is how the file stores anything too big
// to keep whole.
func leoAPIDigest(p []byte) []byte {
	sum := sha256.Sum256(p)
	return sum[:]
}
