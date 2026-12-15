// The shared half of the option comparison. Two tests compile this file: the replay test in
// options_replay_test.go and the writer in testdata/rs_options_writer_test.go. The writer runs
// inside a copy of the upstream package and records what that package answers. The replay rebuilds
// the same calls in this package and compares the answers. What a call needs follows from the case
// and the generator below: the options, the shape, the shard size and the bytes of every input
// shard. The record file therefore holds only the answers.
//
// The cases cover the parity a call writes, the shards a rebuild writes back, and the error of a
// call the package refused. The options of a record name the matrix and the work of the call, which
// is what the two packages can disagree on.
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

// rsOptOut is the path of the record file: the file that the writer half writes and the replay half
// reads when it is named. A plain go test names no file, which makes the writer skip and the replay
// take the file committed next to the replay test.
var rsOptOut = flag.String("rs-options", "",
	"the path of the option record file, which the writer writes and the replay reads")

// rsOptMagic starts the record file, so that a reader can tell it from any other file.
const rsOptMagic = "RSOPT001"

// rsOptInlineLimit is the largest shard the file stores as bytes. A larger shard is stored as its
// SHA-256 digest, which keeps the committed file small next to the bytes of the big shard sizes.
const rsOptInlineLimit = 512

// The methods a record names.
const (
	rsOptNew = iota + 1
	rsOptEncode
	rsOptVerify
	rsOptEncodeIdx
	rsOptUpdate
	rsOptReconstruct
	rsOptReconstructData
	rsOptReconstructSome
)

// rsOptMethodNames names every method for a failure message, indexed by the constant above.
var rsOptMethodNames = []string{
	"New", "Encode", "Verify", "EncodeIdx", "Update", "Reconstruct", "ReconstructData",
	"ReconstructSome",
}

// rsOptNoSize is the size of a record that only names the error of New, which builds no shard.
const rsOptNoSize = -1

// The defects a case applies to the inputs of a method, which the run of each method interprets.
const (
	rsOptClean      = 0  // the inputs a correct caller hands
	rsOptShortList  = 1  // the shard list is one shard short
	rsOptWideShard  = 2  // one shard holds one byte more than the block
	rsOptAllEmpty   = 3  // every shard holds nothing
	rsOptLostOne    = 4  // the first data shard is missing
	rsOptLostParity = 5  // as many shards as the shape has parity shards, drawn from the block
	rsOptLostOver   = 6  // one shard more than the shape can lose, drawn from the block
	rsOptLostTwo    = 7  // the first two data shards are missing
	rsOptLostSome   = 8  // one data shard and the first parity shard are missing
	rsOptLostAll    = 9  // every shard of the block is missing
	rsOptBadIdx     = 10 // the index of EncodeIdx names no data shard
	rsOptFlipped    = 11 // one byte of a parity shard is not the parity byte of the block
	rsOptNoParity   = 12 // the parity list of EncodeIdx holds nothing
)

// rsOptSizesByte is a shard size list that the byte of a record pins, indexed by the case table below.
var rsOptSizesByte = []int{1, 4096}
var rsOptSizesSmall = []int{64}
var rsOptSizesWide = []int{1, 4096, 64}

// rsOptCaseDef is one case of the table: the method it calls, the defects it applies to the inputs of
// that method, and the shard sizes it is recorded with. A defect that needs a parity shard is skipped
// for a shape that has none, which rsOptApplies decides the same way in both halves.
type rsOptCaseDef struct {
	method int
	// defects are the cases the method is recorded with, in the order the file holds them.
	defects []int
	// sizes are the shard sizes of the clean defect; the other defects are recorded small, because
	// what they pin is an error and not a byte.
	sizes []int
}

// rsOptCases is the case table, which both halves walk in this order.
var rsOptCases = []rsOptCaseDef{
	{method: rsOptNew},
	{method: rsOptEncode, defects: []int{rsOptClean, rsOptShortList, rsOptWideShard, rsOptAllEmpty},
		sizes: rsOptSizesWide},
	{method: rsOptVerify, defects: []int{rsOptClean, rsOptFlipped}, sizes: rsOptSizesByte},
	{method: rsOptEncodeIdx, defects: []int{rsOptClean, rsOptBadIdx, rsOptNoParity}, sizes: rsOptSizesByte},
	{method: rsOptUpdate, defects: []int{rsOptClean, rsOptWideShard}, sizes: rsOptSizesByte},
	{method: rsOptReconstruct,
		defects: []int{rsOptLostOne, rsOptLostParity, rsOptLostTwo, rsOptLostOver, rsOptLostAll},
		sizes:   rsOptSizesByte},
	{method: rsOptReconstructData, defects: []int{rsOptLostOne, rsOptLostSome}, sizes: rsOptSizesByte},
	{method: rsOptReconstructSome, defects: []int{rsOptLostOne, rsOptLostSome}, sizes: rsOptSizesByte},
}

// rsOptShapes are the shapes the records run over. They reach a shape with no parity shard, the two
// shapes a storage server encodes, and a shape of one shard each side.
var rsOptShapes = [][2]int{{1, 1}, {2, 1}, {4, 0}, {8, 1}, {4, 2}, {5, 3}, {8, 4}, {12, 4}}

// rsOptSet is one option set of the records: a name for a failure message and the options of a shape.
type rsOptSet struct {
	// name is the option set in a failure message and in the report of the writer.
	name string
	// options builds the options of the set for a shape. The bytes of a hand-written matrix follow
	// from the shape alone, so that both halves hand the very same rows.
	options func(data, parity int) []Option
	// newOnly marks a set whose options New always refuses for a shape with parity shards, which needs
	// no record of a method that never got an encoder.
	newOnly bool
}

// rsOptSets are the option sets of the records. The last three options of a set are what a caller
// handing two matrix options gets, because the last of them decides.
var rsOptSets = []rsOptSet{
	{name: "default", options: nil},
	{name: "cauchy", options: func(int, int) []Option { return []Option{WithCauchyMatrix()} }},
	{name: "jerasure", options: func(int, int) []Option { return []Option{WithJerasureMatrix()} }},
	{name: "par1", options: func(int, int) []Option { return []Option{WithPAR1Matrix()} }},
	{name: "fastoneparity", options: func(int, int) []Option { return []Option{WithFastOneParityMatrix()} }},
	{name: "par1+fastoneparity", options: func(int, int) []Option {
		return []Option{WithPAR1Matrix(), WithFastOneParityMatrix()}
	}},
	{name: "cauchy+fastoneparity", options: func(int, int) []Option {
		return []Option{WithCauchyMatrix(), WithFastOneParityMatrix()}
	}},
	{name: "jerasure+fastoneparity", options: func(int, int) []Option {
		return []Option{WithJerasureMatrix(), WithFastOneParityMatrix()}
	}},
	{name: "cauchy+jerasure", options: func(int, int) []Option {
		return []Option{WithCauchyMatrix(), WithJerasureMatrix()}
	}},
	{name: "par1+cauchy", options: func(int, int) []Option {
		return []Option{WithPAR1Matrix(), WithCauchyMatrix()}
	}},
	{name: "jerasure+par1", options: func(int, int) []Option {
		return []Option{WithJerasureMatrix(), WithPAR1Matrix()}
	}},
	{name: "custom-xor", options: func(data, parity int) []Option {
		return []Option{WithCustomMatrix(rsOptRows(data, parity, 0, 1))}
	}},
	{name: "custom-cauchy", options: func(data, parity int) []Option {
		return []Option{WithCustomMatrix(rsOptCauchyRows(data, parity))}
	}},
	{name: "custom-random", options: func(data, parity int) []Option {
		return []Option{WithCustomMatrix(rsOptRows(data, parity, 1, 1))}
	}},
	{name: "custom-wide", options: func(data, parity int) []Option {
		return []Option{WithCustomMatrix(rsOptRows(data, parity, 2, 2))}
	}},
	{name: "custom-fewrows", newOnly: true, options: func(data, parity int) []Option {
		return []Option{WithCustomMatrix(rsOptRows(data, parity, 3, 1))}
	}},
	{name: "custom-shortcols", newOnly: true, options: func(data, parity int) []Option {
		return []Option{WithCustomMatrix(rsOptRows(data, parity, 4, 1))}
	}},
	{name: "invcache-on", options: func(int, int) []Option { return []Option{WithInversionCache(true)} }},
	{name: "invcache-off", options: func(int, int) []Option { return []Option{WithInversionCache(false)} }},
	{name: "maxg8-minsplit512", options: func(int, int) []Option {
		return []Option{WithMaxGoroutines(8), WithMinSplitSize(512)}
	}},
	{name: "maxg64-minsplit1m", options: func(int, int) []Option {
		return []Option{WithMaxGoroutines(64), WithMinSplitSize(1 << 20)}
	}},
	{name: "maxg1-minsplit64", options: func(int, int) []Option {
		return []Option{WithMaxGoroutines(1), WithMinSplitSize(64)}
	}},
	{name: "minsplit64", options: func(int, int) []Option { return []Option{WithMinSplitSize(64)} }},
	{name: "autogoroutines50k", options: func(int, int) []Option {
		return []Option{WithAutoGoroutines(50000), WithMinSplitSize(1024)}
	}},
}

// rsOptRows draws the parity rows of a hand-written matrix. The kind picks the rows. Kind 0 repeats
// one row of ones per parity shard. Kind 1 draws random coefficients. Kind 2 builds a random matrix
// with spare rows and spare columns that the shape ignores. Kind 3 holds one row too few for the
// shape. Kind 4 holds rows that are one coefficient too short.
func rsOptRows(data, parity, kind, width int) [][]byte {
	rows := parity
	if kind == 2 {
		rows = 2 * parity
	}
	if kind == 3 {
		rows = parity - 1
	}
	cols := data * width
	if kind == 4 {
		cols = data - 1
	}
	if cols < 0 {
		cols = 0
	}
	if rows < 0 {
		rows = 0
	}
	out := make([][]byte, rows)
	for r := range out {
		out[r] = make([]byte, cols)
		switch kind {
		case 0:
			for c := range out[r] {
				out[r][c] = 1
			}
		default:
			seed := rsOptHash(uint64(data), uint64(parity), uint64(kind), uint64(r), uint64(cols))
			rnd := &rsOptRand{state: seed}
			rnd.fill(out[r])
		}
	}
	return out
}

// rsOptCauchyRows returns the parity rows of the Cauchy matrix of the shape. This file builds a
// table of the field on its own and computes the rows from that table. A record thereby pins that a
// hand-written matrix and the matrix option of the same shape give the same bytes.
func rsOptCauchyRows(data, parity int) [][]byte {
	var inv [256]byte
	var exp [256]byte
	var x uint16 = 1
	for i := 0; i < 255; i++ {
		exp[i] = byte(x)
		x <<= 1
		if x&0x100 != 0 {
			x ^= 0x11d
		}
	}
	exp[255] = exp[0]
	var log [256]byte
	for i := 0; i < 255; i++ {
		log[exp[i]] = byte(i)
	}
	for e := 1; e < 256; e++ {
		inv[e] = exp[log[e]^255]
	}
	rows := make([][]byte, parity)
	for p := 0; p < parity; p++ {
		row := make([]byte, data)
		for c := range row {
			// The row of parity p is the row data+p of the coding matrix, whose entry at column c is
			// the inverse of the exclusive-or of the two indices.
			row[c] = inv[byte(data+p)^byte(c)]
		}
		rows[p] = row
	}
	return rows
}

// rsOptHash folds the coordinates of one thing the generator fills into a seed, which both halves run
// the same way.
func rsOptHash(parts ...uint64) uint64 {
	const offset, prime = uint64(0xcbf29ce484222325), uint64(0x100000001b3)
	h := offset
	for _, part := range parts {
		for k := 0; k < 8; k++ {
			h ^= (part >> (8 * k)) & 0xff
			h *= prime
		}
	}
	return h
}

// rsOptRand is splitmix64, the generator that fills the shards and the hand-written matrices.
type rsOptRand struct{ state uint64 }

func (r *rsOptRand) next() uint64 {
	r.state += 0x9E3779B97F4A7C15
	z := r.state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

func (r *rsOptRand) fill(p []byte) {
	for i := 0; i < len(p); {
		v := r.next()
		for k := 0; k < 8 && i < len(p); k++ {
			p[i] = byte(v >> (8 * k))
			i++
		}
	}
}

// rsOptCase names one call: an option set, a method of a shape at a shard size with a defect.
type rsOptCase struct {
	set    int
	method int
	data   int
	parity int
	size   int
	defect int
}

// name says the case in a failure message.
func (c rsOptCase) name() string {
	name := "method"
	if c.method >= 1 && int(c.method) < len(rsOptMethodNames) {
		name = rsOptMethodNames[c.method-1]
	}
	set := "set"
	if c.set < len(rsOptSets) {
		set = rsOptSets[c.set].name
	}
	return fmt.Sprintf("%s %s %dx%d size %d defect %d", set, name, c.data, c.parity, c.size, c.defect)
}

// rsOptSweep walks every case of the table, in the order the file holds them, and calls visit for each.
// It stops when visit reports false.
func rsOptSweep(visit func(rsOptCase) bool) {
	for si := range rsOptSets {
		for _, sp := range rsOptShapes {
			for ci := range rsOptCases {
				def := rsOptCases[ci]
				if rsOptSets[si].newOnly && def.method != rsOptNew {
					// The options of the set are refused by New for a shape with parity shards, so a
					// method that needs an encoder has nothing to record here.
					continue
				}
				for _, defect := range rsOptDefects(def, sp[0], sp[1]) {
					sizes := def.sizes
					if defect != rsOptClean {
						sizes = rsOptSizesSmall
					}
					if def.method == rsOptNew {
						sizes = []int{rsOptNoSize}
					}
					for _, size := range sizes {
						c := rsOptCase{
							set: si, method: def.method, data: sp[0], parity: sp[1],
							size: size, defect: defect,
						}
						if !visit(c) {
							return
						}
					}
				}
			}
		}
	}
}

// rsOptDefects is the defects a case of a shape is recorded with. A defect that names a shard the shape
// does not have is dropped.
func rsOptDefects(def rsOptCaseDef, data, parity int) []int {
	if def.method == rsOptNew {
		return []int{rsOptClean}
	}
	var out []int
	for _, defect := range def.defects {
		switch defect {
		case rsOptLostParity, rsOptLostOver, rsOptLostSome, rsOptNoParity:
			if parity < 1 {
				continue
			}
		case rsOptLostTwo:
			if data < 2 {
				continue
			}
		}
		out = append(out, defect)
	}
	return out
}

// rsOptResult is what a call left behind: the error it answered with, whether Verify found the block
// intact, and the shard list as the caller sees it afterwards.
type rsOptResult struct {
	err    error
	ok     bool
	shards [][]byte
}

// rsOptEncoder builds the encoder of a case, which is the first thing both halves of the comparison do.
func rsOptEncoder(c rsOptCase) (Encoder, error) {
	var opts []Option
	if fn := rsOptSets[c.set].options; fn != nil {
		opts = fn(c.data, c.parity)
	}
	return New(c.data, c.parity, opts...)
}

// rsOptBlock returns the complete block of a case: the data shards that the generator fills and the
// parity shards that the package computes for them.
func rsOptBlock(c rsOptCase) [][]byte {
	shards := make([][]byte, c.data+c.parity)
	for i := range c.data {
		shards[i] = rsOptBytes(c, 0, i, c.size)
	}
	for i := c.data; i < len(shards); i++ {
		shards[i] = make([]byte, c.size)
	}
	enc, err := rsOptEncoder(c)
	if err != nil {
		panic(fmt.Sprintf("%s: the shape does not build: %v", c.name(), err))
	}
	if err := enc.Encode(shards); err != nil {
		panic(fmt.Sprintf("%s: the block does not encode: %v", c.name(), err))
	}
	return shards
}

// rsOptBytes draws n bytes of the stream of one shard of a case.
func rsOptBytes(c rsOptCase, role byte, shardIdx, n int) []byte {
	out := make([]byte, n)
	seed := rsOptHash(uint64(c.set), uint64(c.method), uint64(c.data), uint64(c.parity),
		uint64(c.size), uint64(c.defect), uint64(role), uint64(shardIdx))
	(&rsOptRand{state: seed}).fill(out)
	return out
}

// rsOptLostSet is the shard indices a rebuild case drops, and whether they are more than the shape can
// lose.
func rsOptLostSet(c rsOptCase) []int {
	total := c.data + c.parity
	var want int
	switch c.defect {
	case rsOptLostOne:
		return []int{0}
	case rsOptLostTwo:
		return []int{0, 1}
	case rsOptLostSome:
		return []int{0, c.data}
	case rsOptLostParity:
		want = c.parity
	case rsOptLostOver:
		want = c.parity + 1
	case rsOptLostAll:
		want = total
	}
	lost := make([]int, 0, want)
	seed := rsOptHash(uint64(c.set), uint64(c.method), uint64(c.data), uint64(c.parity),
		uint64(c.defect), uint64(c.size), 3)
	rnd := &rsOptRand{state: seed}
	for len(lost) < want {
		candidate := int(rnd.next() % uint64(total))
		seen := false
		for _, e := range lost {
			if e == candidate {
				seen = true
			}
		}
		if !seen {
			lost = append(lost, candidate)
		}
	}
	return lost
}

// rsOptRun makes the call of a case and returns what it left behind. Both halves call this, so the
// inputs of a record are rebuilt rather than read.
func rsOptRun(c rsOptCase) rsOptResult {
	enc, err := rsOptEncoder(c)
	if err != nil {
		return rsOptResult{err: err}
	}
	total := c.data + c.parity
	switch c.method {
	case rsOptNew:
		return rsOptResult{}

	case rsOptEncode:
		block := rsOptBlock(c)
		list := append(make([][]byte, 0, total+1), block...)
		switch c.defect {
		case rsOptShortList:
			list = list[:total-1]
		case rsOptWideShard:
			list[1%total] = rsOptBytes(c, 1, 1%total, c.size+1)
		case rsOptAllEmpty:
			for i := range list {
				list[i] = []byte{}
			}
		}
		return rsOptResult{err: enc.Encode(list), shards: list}

	case rsOptVerify:
		block := rsOptBlock(c)
		list := append(make([][]byte, 0, total), block...)
		if c.defect == rsOptFlipped && c.parity > 0 {
			list[c.data][0] ^= 0x20
		}
		ok, err := enc.Verify(list)
		return rsOptResult{err: err, ok: ok, shards: list}

	case rsOptEncodeIdx:
		parity := make([][]byte, c.parity)
		for i := range parity {
			parity[i] = make([]byte, c.size)
		}
		idx := c.data - 1
		switch c.defect {
		case rsOptBadIdx:
			idx = c.data
		case rsOptNoParity:
			for i := range parity {
				parity[i] = nil
			}
		}
		dataShard := rsOptBytes(c, 2, min(max(idx, 0), c.data-1), c.size)
		return rsOptResult{err: enc.EncodeIdx(dataShard, idx, parity), shards: parity}

	case rsOptUpdate:
		block := rsOptBlock(c)
		changed := 1 % c.data
		newer := make([][]byte, c.data)
		newer[changed] = rsOptBytes(c, 4, changed, c.size)
		if c.defect == rsOptWideShard {
			newer[changed] = rsOptBytes(c, 4, changed, c.size+1)
		}
		return rsOptResult{err: enc.Update(block, newer), shards: block}

	case rsOptReconstruct, rsOptReconstructData, rsOptReconstructSome:
		block := rsOptBlock(c)
		for _, index := range rsOptLostSet(c) {
			block[index] = nil
		}
		switch c.method {
		case rsOptReconstruct:
			return rsOptResult{err: enc.Reconstruct(block), shards: block}
		case rsOptReconstructData:
			return rsOptResult{err: enc.ReconstructData(block), shards: block}
		}
		return rsOptResult{err: enc.ReconstructSome(block, rsOptRequired(c, block)), shards: block}
	}
	panic(fmt.Sprintf("no method %d", c.method))
}

// rsOptRequired is the required list of a ReconstructSome case. One list is as long as the shape
// and asks for every missing shard. The other is as long as the data shards and asks only for the
// data shard the case dropped.
func rsOptRequired(c rsOptCase, block [][]byte) []bool {
	total := c.data + c.parity
	list := make([]bool, total)
	switch c.defect {
	case rsOptLostOne:
		for i := range list {
			list[i] = true
		}
	case rsOptLostSome:
		list = make([]bool, c.data)
		list[0] = true
	}
	return list
}

// The tags of a stored shard and of a stored blob.
const (
	rsOptTagNil    = 0
	rsOptTagShard  = 1
	rsOptTagInline = 0
	rsOptTagDigest = 1
)

// The flags of a stored shard.
const (
	rsOptFlagBytes  = 1 << 0 // the shard holds the bytes of the block rather than a digest
	rsOptFlagAbsent = 1 << 1 // the shard holds nothing
)

// rsOptErrs is the error table of the records: index 0 is no error, and every other entry is an error
// that a call may answer with. A record stores the index, and the replay compares with errors.Is, so a
// joined error is found by its sentinel.
var rsOptErrs = []error{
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

// rsOptErrSentinels names the errors of the tables that a caller cannot reach with errors.Is from the
// outside, because the package keeps them to itself. Both packages of the comparison keep an error of
// this text to themselves too, so a record of one is comparable.
var rsOptErrSentinels = []error{errSingular}

// rsOptErrTexts names, by their message, the errors of a New call that both packages keep to themselves,
// so that a record can tell them apart without reaching inside a package.
var rsOptErrTexts = []string{
	"coding matrix must contain at least parityShards rows",
	"coding matrix must contain at least dataShards columns",
}

// rsOptErrOther is the code of an error that none of the tables names, whose message the record then
// carries.
const rsOptErrOther = 254

// rsOptErrText is the message of an error that the tables do not name.
func rsOptErrText(err error) []byte { return []byte(err.Error()) }

// rsOptErrCode is the code of an error: its index in the tables, rsOptErrOther where none of them names
// it.
func rsOptErrCode(err error) int {
	if err == nil {
		return 0
	}
	for i := 1; i < len(rsOptErrs); i++ {
		if errors.Is(err, rsOptErrs[i]) {
			return i
		}
	}
	for i, sentinel := range rsOptErrSentinels {
		if errors.Is(err, sentinel) {
			return len(rsOptErrs) + i
		}
	}
	for i, text := range rsOptErrTexts {
		if err.Error() == text {
			return len(rsOptErrs) + len(rsOptErrSentinels) + i
		}
	}
	return rsOptErrOther
}

// rsOptErrName names an error code of a record for a report.
func rsOptErrName(code int) string {
	switch {
	case code == 0:
		return "no error"
	case code < len(rsOptErrs):
		return rsOptErrs[code].Error()
	case code < len(rsOptErrs)+len(rsOptErrSentinels):
		return rsOptErrSentinels[code-len(rsOptErrs)].Error()
	case code < len(rsOptErrs)+len(rsOptErrSentinels)+len(rsOptErrTexts):
		return rsOptErrTexts[code-len(rsOptErrs)-len(rsOptErrSentinels)]
	}
	return "an error the tables do not name"
}

// rsOptErrCodes is the error codes of a count map, in the order of the codes.
func rsOptErrCodes(perErr map[int]int) []int {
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

// rsOptDigest is the SHA-256 digest of a run of bytes.
func rsOptDigest(p []byte) []byte {
	sum := sha256.Sum256(p)
	return sum[:]
}
