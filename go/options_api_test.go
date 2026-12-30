package reedsolomon

import (
	"bytes"
	"errors"
	"fmt"
	"math/bits"
	"runtime"
	"sync"
	"testing"
)

// Tests of the option constructors of the coding matrix, of the inversion cache, and of the smallest
// byte range a coding call gives a goroutine.
//
// The bytes a matrix option codes are compared against the field arithmetic of the package applied to
// the rows the codec holds. That field answer is what a kernel has to reproduce, whatever table of the
// CPU the kernel runs from. The agreement with the reference codec on the same options is the record
// file of TestReplayRSOptionsRecords.

// optShapes are the shapes an option test codes. Every matrix of the family has a parity row that
// differs from the parity rows of the other matrices at these widths.
var optShapes = [][2]int{{4, 2}, {7, 4}, {8, 4}, {9, 4}, {10, 4}, {12, 4}, {12, 6}}

// optMatrixSets are the matrix options an option test asks for. custom says that parity rows of ones join
// the options, which has to happen per shape. A locally reconstructible code asks for such rows.
var optMatrixSets = []struct {
	name   string
	opts   []Option
	custom bool
}{
	{name: "default"},
	{name: "cauchy", opts: []Option{WithCauchyMatrix()}},
	{name: "jerasure", opts: []Option{WithJerasureMatrix()}},
	{name: "par1", opts: []Option{WithPAR1Matrix()}},
	{name: "fastoneparity", opts: []Option{WithFastOneParityMatrix()}},
	{name: "par1 and fastoneparity", opts: []Option{WithPAR1Matrix(), WithFastOneParityMatrix()}},
	{name: "cauchy and jerasure", opts: []Option{WithCauchyMatrix(), WithJerasureMatrix()}},
	{name: "custom", custom: true},
}

// optParityFromRows codes the parity rows over the data shards with the field arithmetic of the
// package. The function does one multiply per coefficient and byte. That answer is the answer every
// kernel of every table has to give.
func optParityFromRows(rows [][]byte, inputs [][]byte, size int) [][]byte {
	out := make([][]byte, len(rows))
	for p, row := range rows {
		acc := make([]byte, size)
		for c, coef := range row {
			if coef == 0 {
				continue
			}
			input := inputs[c]
			for b := range acc {
				acc[b] ^= fieldMultiply(coef, input[b])
			}
		}
		out[p] = acc
	}
	return out
}

// TestMatrixOptionsCodeWhatTheirRowsSay runs every matrix option over the shapes of optShapes and
// compares each parity shard with the same rows multiplied out a byte at a time. A kernel that took its
// coefficients from somewhere else than the rows of the codec fails here. The case the test watches for
// is a coefficient-bit row of the dispatch table that serves a matrix the row was not built for.
func TestMatrixOptionsCodeWhatTheirRowsSay(t *testing.T) {
	for _, shape := range optShapes {
		dataShards, parityShards := shape[0], shape[1]
		for _, set := range optMatrixSets {
			opts := append([]Option(nil), set.opts...)
			if set.custom {
				opts = append(opts, WithCustomMatrix(rsOptRows(dataShards, parityShards, 0, 1)))
			}
			enc := mustNew(t, dataShards, parityShards, opts...)
			rs := enc.(*reedSolomon)
			size := 4096
			shards := codedBlock(t, rs, dataShards, parityShards, size, uint64(dataShards)*4096+uint64(parityShards))
			want := optParityFromRows(rs.parity, shards[:dataShards], size)
			for p := range parityShards {
				if !bytes.Equal(shards[dataShards+p], want[p]) {
					t.Errorf("%dx%d %s: parity shard %d differs\n  rows gave %s\n  codec gave  %s",
						dataShards, parityShards, set.name, p, recordPreview(want[p]), recordPreview(shards[dataShards+p]))
				}
			}
			if ok, err := rs.Verify(shards); err != nil || !ok {
				t.Errorf("%dx%d %s: the block the codec wrote does not verify: %v %v", dataShards, parityShards, set.name, ok, err)
			}
		}
	}
}

// TestMatrixOptionsOfOneKindLetTheLastOneDecide asks for two of the three matrix options. The test
// checks that the parity is that of the option named last. That is how the options of one kind are
// documented to behave.
func TestMatrixOptionsOfOneKindLetTheLastOneDecide(t *testing.T) {
	const dataShards, parityShards, size = 8, 4, 1024
	cases := []struct {
		name     string
		together []Option
		single   Option
	}{
		{name: "jerasure last", together: []Option{WithPAR1Matrix(), WithCauchyMatrix(), WithJerasureMatrix()}, single: WithJerasureMatrix()},
		{name: "par1 last", together: []Option{WithJerasureMatrix(), WithCauchyMatrix(), WithPAR1Matrix()}, single: WithPAR1Matrix()},
		{name: "cauchy last", together: []Option{WithJerasureMatrix(), WithPAR1Matrix(), WithCauchyMatrix()}, single: WithCauchyMatrix()},
	}
	for _, tc := range cases {
		plain := mustNew(t, dataShards, parityShards, tc.single).(*reedSolomon)
		mixed := mustNew(t, dataShards, parityShards, tc.together...).(*reedSolomon)
		if !bytes.Equal(flatRows(plain.parity), flatRows(mixed.parity)) {
			t.Errorf("%s: the rows of the two codecs differ", tc.name)
		}
	}
}

// TestCustomMatrixDecidesOverTheMatrixOptions asks for a custom matrix beside each of the other matrix
// options and checks that the parity is that of the custom rows alone.
func TestCustomMatrixDecidesOverTheMatrixOptions(t *testing.T) {
	const dataShards, parityShards, size = 8, 4, 1024
	rows := rsOptRows(dataShards, parityShards, 0, 1)
	alone := mustNew(t, dataShards, parityShards, WithCustomMatrix(rows)).(*reedSolomon)
	for _, other := range []Option{WithCauchyMatrix(), WithJerasureMatrix(), WithPAR1Matrix(), WithFastOneParityMatrix()} {
		mixed := mustNew(t, dataShards, parityShards, other, WithCustomMatrix(rows)).(*reedSolomon)
		if !bytes.Equal(flatRows(alone.parity), flatRows(mixed.parity)) {
			t.Errorf("a custom matrix beside %T does not code what its rows say", other)
		}
	}
}

// TestFastOneParityMatrixCodesTheExclusiveOrOfOneParityShape checks the one parity shape against the
// exclusive-or of the data shards, and that the same option asks for nothing where the shape has more
// parity shards than one.
func TestFastOneParityMatrixCodesTheExclusiveOrOfOneParityShape(t *testing.T) {
	const dataShards, size = 8, 1024
	enc := mustNew(t, dataShards, 1, WithFastOneParityMatrix()).(*reedSolomon)
	shards := codedBlock(t, enc, dataShards, 1, size, 7)
	want := optParityFromRows(rsOptRows(dataShards, 1, 0, 1), shards[:dataShards], size)
	if !bytes.Equal(shards[dataShards], want[0]) {
		t.Errorf("the one parity shard is not the exclusive-or of the data shards")
	}

	withTwo := mustNew(t, dataShards, 2, WithFastOneParityMatrix()).(*reedSolomon)
	defaulted := mustNew(t, dataShards, 2).(*reedSolomon)
	if !bytes.Equal(flatRows(withTwo.parity), flatRows(defaulted.parity)) {
		t.Errorf("the option changed the rows of a shape of two parity shards, where it asks for nothing")
	}
}

// TestJerasureAndPAR1MatricesStartWithAnExclusiveOrRow checks the property both matrices are named for:
// the first parity shard is the exclusive-or of the data shards.
func TestJerasureAndPAR1MatricesStartWithAnExclusiveOrRow(t *testing.T) {
	for _, set := range optMatrixSets {
		if set.name != "jerasure" && set.name != "par1" {
			continue
		}
		enc := mustNew(t, 8, 4, set.opts...).(*reedSolomon)
		for c, coef := range enc.parity[0] {
			if coef != 1 {
				t.Fatalf("%s: coefficient %d of the first parity row is %d, not one", set.name, c, coef)
			}
		}
	}
}

// TestCustomMatrixRefusesRowsThatDoNotFitTheShape checks the two errors of a custom matrix that does
// not cover the shape, with the text a caller of the reference codec sees.
func TestCustomMatrixRefusesRowsThatDoNotFitTheShape(t *testing.T) {
	_, err := New(4, 3, WithCustomMatrix(rsOptRows(4, 2, 0, 1)))
	if !errors.Is(err, errCustomRows) {
		t.Errorf("too few rows gave %v", err)
	}
	if err == nil || err.Error() != "coding matrix must contain at least parityShards rows" {
		t.Errorf("too few rows gave the text %q", err)
	}
	short := rsOptRows(4, 3, 0, 1)
	short[1] = short[1][:3]
	_, err = New(4, 3, WithCustomMatrix(short))
	if !errors.Is(err, errCustomCols) {
		t.Errorf("too few columns gave %v", err)
	}
	if err == nil || err.Error() != "coding matrix must contain at least dataShards columns" {
		t.Errorf("too few columns gave the text %q", err)
	}
}

// TestNewCopiesTheRowsOfACustomMatrix hands New rows, changes them afterwards, and checks that the
// codec still codes the rows it was given.
func TestNewCopiesTheRowsOfACustomMatrix(t *testing.T) {
	rows := rsOptRows(4, 2, 0, 1)
	enc := mustNew(t, 4, 2, WithCustomMatrix(rows)).(*reedSolomon)
	for c := range rows[0] {
		rows[0][c] = 0
	}
	shards := codedBlock(t, enc, 4, 2, 512, 11)
	want := optParityFromRows([][]byte{{1, 1, 1, 1}, {1, 1, 1, 1}}, shards[:4], 512)
	if !bytes.Equal(shards[4], want[0]) {
		t.Errorf("the codec coded the rows the caller changed after New")
	}
}

// TestInversionCacheMakesOneInversionPerLostPattern rebuilds the same shard pattern twice and a second
// pattern once, and counts the inversions the codec had to work out.
func TestInversionCacheMakesOneInversionPerLostPattern(t *testing.T) {
	const dataShards, parityShards, size = 8, 4, 2048
	enc := mustNew(t, dataShards, parityShards).(*reedSolomon)
	if enc.cache == nil {
		t.Fatal("New left a codec without a cache, which is on by default")
	}
	original := codedBlock(t, enc, dataShards, parityShards, size, 3)
	for _, lost := range [][]int{{0, 3}, {0, 3}, {1, 2}} {
		if why := rebuildDiffers(enc, original, lost...); why != "" {
			t.Fatal(why)
		}
	}
	if got := enc.cache.made; got != 2 {
		t.Errorf("three rebuilds of two patterns made %d inversions, want 2", got)
	}
	if got := len(enc.cache.byKey); got != 2 {
		t.Errorf("the cache holds %d patterns, want 2", got)
	}
}

// TestInversionCacheOffKeepsNothing turns the cache off and checks that the codec keeps no inverse and
// still rebuilds.
func TestInversionCacheOffKeepsNothing(t *testing.T) {
	const dataShards, parityShards, size = 8, 4, 2048
	enc := mustNew(t, dataShards, parityShards, WithInversionCache(false)).(*reedSolomon)
	if enc.cache != nil {
		t.Fatal("the option left a cache on the codec")
	}
	original := codedBlock(t, enc, dataShards, parityShards, size, 5)
	for range 3 {
		if why := rebuildDiffers(enc, original, 2, 7); why != "" {
			t.Fatal(why)
		}
	}
}

// TestInversionCacheStaysWithinItsBounds rebuilds more patterns than either bound of the cache holds and
// checks the bounds afterwards, with the entries the cache still answers for.
func TestInversionCacheStaysWithinItsBounds(t *testing.T) {
	const dataShards, parityShards, size = 12, 4, 32
	enc := mustNew(t, dataShards, parityShards).(*reedSolomon)
	original := codedBlock(t, enc, dataShards, parityShards, size, 13)
	// Four lost shards of sixteen give more patterns than the bound of patterns the cache holds. The
	// pattern bound is the bound that binds for a shape this narrow, because an inverse of it costs a
	// byte per shard pair.
	patterns := 0
	for mask := range uint(1) << (dataShards + parityShards) {
		if bits.OnesCount(mask) != parityShards {
			continue
		}
		var lost []int
		for index := range dataShards + parityShards {
			if mask>>index&1 != 0 {
				lost = append(lost, index)
			}
		}
		if why := rebuildDiffers(enc, original, lost...); why != "" {
			t.Fatal(why)
		}
		patterns++
	}
	if patterns <= maxCachePatterns {
		t.Fatalf("the walk rebuilt %d patterns, which does not pass the bound of %d", patterns, maxCachePatterns)
	}
	enc.cache.mu.Lock()
	entries, held := len(enc.cache.order), enc.cache.bytes
	enc.cache.mu.Unlock()
	if entries > maxCachePatterns {
		t.Errorf("the cache holds %d patterns, above the bound of %d", entries, maxCachePatterns)
	}
	if held > maxCacheBytes {
		t.Errorf("the cache holds %d coefficient bytes, above the bound of %d", held, maxCacheBytes)
	}
}

// TestInversionCacheServesManyGoroutines rebuilds from eight goroutines at once, which is what the race
// detector of a test run watches, and checks that every reader got its shards back.
//
// The invariant the test guards: the readers share one cache. Each pattern of lost shards is inverted
// exactly once, however the readers interleave. The shards that come back hold the bytes that went in.
func TestInversionCacheServesManyGoroutines(t *testing.T) {
	// The inverse of a shape this wide takes long enough that the readers meet in the cache.
	const dataShards, parityShards, size, readers = 100, 30, 256, 8
	enc := mustNew(t, dataShards, parityShards).(*reedSolomon)
	original := codedBlock(t, enc, dataShards, parityShards, size, 17)
	const distinct = 4 // the first and the third set are the same pattern
	var sets [][]int
	for _, first := range []int{0, 20, 0, 100, 50} {
		var lost []int
		for i := range parityShards {
			lost = append(lost, first+i)
		}
		sets = append(sets, lost)
	}
	var wg sync.WaitGroup
	bad := make([]string, readers)
	// The readers start together and ask for the patterns in the same order. A pattern that one of them
	// inverts is then a pattern that the others wait for.
	start := make(chan struct{})
	for g := range readers {
		wg.Go(func() {
			<-start
			for round := range 20 {
				if reason := rebuildDiffers(enc, original, sets[round%len(sets)]...); reason != "" {
					bad[g] = reason
					return
				}
			}
		})
	}
	close(start)
	wg.Wait()
	for g, failure := range bad {
		if failure != "" {
			t.Fatalf("reader %d: %s", g, failure)
		}
	}
	if got := enc.cache.made; got != distinct {
		t.Errorf("%d inversions for %d patterns, so a pattern was inverted more than once, or a pattern was rebuilt without inverting it", got, distinct)
	}
	// A rebuild of a pattern the cache holds costs no inversion, which the serial pass checks while no
	// other reader is at work in the cache.
	made := enc.cache.made
	for _, lost := range sets {
		if reason := rebuildDiffers(enc, original, lost...); reason != "" {
			t.Errorf("the rebuild of %v outside the goroutines: %s", lost, reason)
		}
	}
	if extra := enc.cache.made - made; extra != 0 {
		t.Errorf("%d rebuilds of the patterns the cache holds asked for %d more inversions", len(sets), extra)
	}
}

// TestMinSplitSizeKeepsRangesAboveIt encodes a big block with a large count of goroutines and a
// minimum range. The test compares the parity with that of the same block coded a shard at a time by
// one goroutine.
func TestMinSplitSizeKeepsRangesAboveIt(t *testing.T) {
	const dataShards, parityShards, size = 12, 4, 1 << 20
	split := mustNew(t, dataShards, parityShards, WithMaxGoroutines(64), WithMinSplitSize(64<<10)).(*reedSolomon)
	plain := mustNew(t, dataShards, parityShards, WithMaxGoroutines(1)).(*reedSolomon)
	// The range of a call reaches the minimum the option asked for, and a block shorter than that
	// minimum is coded by one goroutine instead of being cut below it.
	if chunk, ok := split.splitRange(size); !ok || chunk < 64<<10 {
		t.Errorf("a range of a %d byte block is %d bytes, want at least the minimum of %d", size, chunk, 64<<10)
	}
	if _, ok := split.splitRange(1024); ok {
		t.Errorf("a block of 1024 bytes was split, although the minimum range is %d bytes", 64<<10)
	}
	coded := codedBlock(t, split, dataShards, parityShards, size, 23)
	one := codedBlock(t, plain, dataShards, parityShards, size, 23)
	for p := range parityShards {
		if !bytes.Equal(coded[dataShards+p], one[dataShards+p]) {
			t.Errorf("parity shard %d of a split encode differs from that of an unsplit one", p)
		}
	}
}

// TestRangesFollowTheTuningOfTheCodec checks the byte range of a coding call for every shape and every
// count of goroutines, byte minimum and shard size an option set leaves. The test guards four things.
// The ranges of a split call tile the block. No range is shorter than the byte minimum of the codec, or
// shorter than a round of the kernel of the codec. A range is a whole count of rounds. The call does
// not start more goroutines than the codec allows.
func TestRangesFollowTheTuningOfTheCodec(t *testing.T) {
	sizes := []int{0, 1, 64, 1024, 4096, 16384, 87382, 1 << 20}
	for _, shape := range optShapes {
		dataShards, parityShards := shape[0], shape[1]
		shardSize := (dataShards + parityShards) * 4096
		for _, maxGoroutines := range []int{0, 1, 2, 8, 384} {
			for _, minSplitSize := range []int{0, 1 << 10, 4 << 10, 64 << 10} {
				for _, autoShardSize := range []int{0, 1024, 16384, shardSize} {
					opts := []Option{WithMaxGoroutines(maxGoroutines), WithMinSplitSize(minSplitSize),
						WithAutoGoroutines(autoShardSize)}
					enc := mustNew(t, dataShards, parityShards, opts...).(*reedSolomon)
					for _, size := range sizes {
						what := fmt.Sprintf("%dx%d %d goroutines, %d byte minimum, shard size %d, %d bytes",
							dataShards, parityShards, maxGoroutines, minSplitSize, autoShardSize, size)
						chunk, split := enc.splitRange(size)
						if !split {
							if enc.maxGoroutines > 1 && size > enc.minSplitSize {
								t.Errorf("%s: the call was not split, although %d goroutines are allowed and the block is above the %d byte minimum",
									what, enc.maxGoroutines, enc.minSplitSize)
							}
							continue
						}
						if chunk < enc.minSplitSize {
							t.Errorf("%s: a range of %d bytes is below the minimum of %d", what, chunk, enc.minSplitSize)
						}
						if enc.roundBytes > 1 && chunk%enc.roundBytes != 0 {
							t.Errorf("%s: a range of %d bytes is not a whole count of the %d byte rounds of the kernel",
								what, chunk, enc.roundBytes)
						}
						covered, ranges := 0, 0
						for start := 0; start < size; start += chunk {
							ranges++
							covered += min(chunk, size-start)
						}
						if covered != size {
							t.Errorf("%s: the %d ranges of %d bytes cover %d of the %d bytes", what, ranges, chunk, covered, size)
						}
						if ranges > enc.maxGoroutines {
							t.Errorf("%s: the call starts %d goroutines, above the %d the codec allows", what, ranges, enc.maxGoroutines)
						}
					}
				}
			}
		}
	}
}

// TestNewDefaultsOfTheRebuildOptions records what New leaves the cache, the goroutine count and the
// minimum range at, which the comparison with the reference codec of the family is written down from.
func TestNewDefaultsOfTheRebuildOptions(t *testing.T) {
	enc := mustNew(t, 4, 2).(*reedSolomon)
	if enc.cache == nil {
		t.Errorf("New left the inversion cache off")
	}
	// The smallest range of a call follows from the data cache of a core and the count of parity
	// shards, and never goes below the floor of one kibibyte.
	if enc.minSplitSize < minSplitFloor {
		t.Errorf("New set a minimum range of %d bytes, want at least %d", enc.minSplitSize, minSplitFloor)
	}
	// The goroutine count starts from the default and the kernel family of the machine caps it.
	if enc.maxGoroutines > defaultMaxGoroutines {
		t.Errorf("New set %d goroutines, more than the default of %d", enc.maxGoroutines, defaultMaxGoroutines)
	}
	if limit := enc.kern.spread().goroutineLimit; limit > 0 && enc.maxGoroutines > limit {
		t.Errorf("New set %d goroutines, above the %d that the kernels of the codec are capped at",
			enc.maxGoroutines, limit)
	}
	if enc.roundBytes < cacheLine {
		t.Errorf("the kernel of the codec rounds a range to %d bytes, below the %d byte cache line",
			enc.roundBytes, cacheLine)
	}
}

// TestAutoGoroutinesOfASmallShardRunsOneCall pins one answer of the tuning. A caller that names a shard
// size the tuning cannot share out gets a codec whose calls are not split at all. That is the answer
// the tuning gives for a shard below two ranges.
func TestAutoGoroutinesOfASmallShardRunsOneCall(t *testing.T) {
	enc := mustNew(t, 12, 4, WithAutoGoroutines(2)).(*reedSolomon)
	if enc.maxGoroutines != 1 {
		t.Errorf("a shard of 2 bytes left %d goroutines, want the call left to one", enc.maxGoroutines)
	}
	if _, split := enc.splitRange(2); split {
		t.Errorf("a block of 2 bytes is split although the codec holds %d goroutines", enc.maxGoroutines)
	}
}

// autoBlockCap is the largest count of goroutines [autoBlockFloor] leaves a codec of the shape that
// codes a shard of shardSize bytes. The count is the whole block of the codec, the two shard counts
// times the shard size, over the floor. The count is at least one, and at most the cap of the kernel
// family of the codec.
func autoBlockCap(dataShards, parityShards, shardSize, goroutineLimit int) int {
	block := (dataShards + parityShards) * shardSize
	want := max(1, block/autoBlockFloor)
	if goroutineLimit > 0 && want > goroutineLimit {
		want = goroutineLimit
	}
	return want
}

// TestAutoCodecRangesReachTheBlockFloor checks the goroutine count and the byte range of every block
// size of benchFreshSizes for the shapes of BenchmarkBlock. Each case names the shard size that block
// leaves and builds the codec with [WithAutoGoroutines] of it.
//
// The test guards two things. The count of such a codec stays at the whole block over [autoBlockFloor]
// at the most. Only the cap of the kernel family of the codec and a program of one core may cut that
// count down. A coding call over that block never leaves a goroutine below the floor.
func TestAutoCodecRangesReachTheBlockFloor(t *testing.T) {
	for _, shape := range benchBlockShapes {
		data, parity := shape[0], shape[1]
		for _, blockSize := range benchFreshSizes {
			shardSize := benchBlockShardSize(data, blockSize)
			enc := mustNew(t, data, parity, WithAutoGoroutines(shardSize)).(*reedSolomon)
			// The floor answers the count of an auto codec first, and only the cap of the kernels of
			// the codec and a program of one core may answer below it.
			want := autoBlockCap(data, parity, shardSize, enc.kern.spread().goroutineLimit)
			if runtime.GOMAXPROCS(0) < 2 {
				want = 1
			}
			if enc.maxGoroutines > want {
				t.Errorf("%dx%d at a %d byte block: the codec holds %d goroutines, above the %d that leaves every goroutine %d bytes of the %d byte block, which is the whole block over the floor of %d bytes",
					data, parity, blockSize, enc.maxGoroutines, want, autoBlockFloor, blockSize,
					autoBlockFloor)
			}
			// Every goroutine of a call over the whole block codes the same byte range of every
			// shard of the block. The bytes of the block that one goroutine codes are that range
			// times the two shard counts.
			chunk, split := enc.splitRange(shardSize)
			if coded := (data + parity) * chunk; split && coded < autoBlockFloor {
				t.Errorf("%dx%d at a %d byte block: a coding call codes %d block bytes per goroutine, below the floor of %d",
					data, parity, blockSize, coded, autoBlockFloor)
			}
		}
	}
}

// TestMinSplitSizeTurnsTheAutoBlockFloorOff pins that naming a byte minimum with [WithMinSplitSize] leaves
// the ranges of an auto codec to that minimum. The invariant is how the byte minimum of the tuning cuts a
// block. The codec of a 1 MiB block of the shape 8x4 has a shard of 128 KiB. That shard leaves the whole
// block below one floor. That codec codes its calls on one goroutine. The codec of the same shard size
// that names a minimum of 16 KiB holds more goroutines than one. That codec shares a block out over as
// many ranges as its own count allows.
func TestMinSplitSizeTurnsTheAutoBlockFloorOff(t *testing.T) {
	if cores := runtime.GOMAXPROCS(0); cores < 2 {
		t.Skipf("the program has %d cores, so the tuning leaves every call to one goroutine", cores)
	}
	const dataShards, parityShards = 8, 4
	shardSize := benchShardSize(dataShards)
	floored := mustNew(t, dataShards, parityShards, WithAutoGoroutines(shardSize)).(*reedSolomon)
	if want := autoBlockCap(dataShards, parityShards, shardSize,
		floored.kern.spread().goroutineLimit); want != 1 || floored.maxGoroutines != want {
		t.Errorf("a codec of a %d byte shard of the shape %dx%d holds %d goroutines, want %d: the whole block of %d bytes is below the floor of %d bytes",
			shardSize, dataShards, parityShards, floored.maxGoroutines, want,
			(dataShards+parityShards)*shardSize, autoBlockFloor)
	}
	if _, split := floored.splitRange(benchBlock); split {
		t.Errorf("a call over %d bytes was shared out, although the codec holds %d goroutines",
			benchBlock, floored.maxGoroutines)
	}
	// The named minimum is below half the shard size. That minimum is the other answer that leaves a
	// block to one goroutine. Once the floor is out, the named minimum is the only rule that cuts a
	// range of this codec.
	named := mustNew(t, dataShards, parityShards, WithAutoGoroutines(shardSize), WithMinSplitSize(16<<10)).(*reedSolomon)
	if named.maxGoroutines <= floored.maxGoroutines {
		t.Errorf("naming a byte minimum left the codec of a %d byte shard at %d goroutines, which is the count of the %d byte block floor",
			shardSize, named.maxGoroutines, autoBlockFloor)
	}
	chunk, split := named.splitRange(benchBlock)
	if !split {
		t.Fatalf("a call over %d bytes was left to one goroutine, although the codec names a minimum of %d bytes and holds %d goroutines",
			benchBlock, named.minSplitSize, named.maxGoroutines)
	}
	if ranges := (benchBlock + chunk - 1) / chunk; ranges > named.maxGoroutines {
		t.Errorf("a call over %d bytes starts %d ranges of %d bytes, above the %d goroutines of the codec",
			benchBlock, ranges, chunk, named.maxGoroutines)
	}
}

// TestUpdateRangesKeepTheBytesTheDivideLeftThem checks that an update cuts its block by the plain
// divide rather than by whole rounds of the kernel. The invariant is how an update cuts its block. The
// range of an update is the block divided by the goroutine count of the codec, floored at the byte
// minimum of it, with nothing rounded up. The range of an encode of the same block is that same number
// rounded up to a whole count of rounds. The goroutine count of an auto codec stays at the whole block
// over autoBlockFloor at the most. An update over a block whose last range is ragged still gives the
// parity of the same update coded by one goroutine.
func TestUpdateRangesKeepTheBytesTheDivideLeftThem(t *testing.T) {
	const dataShards, parityShards = 12, 4
	// A block that is not a whole count of any round of any kernel, so that the last range of an
	// update ends between two rounds of the kernel.
	const size = 87382
	// A shard size whose whole block is two floors. The floor therefore cuts the goroutine count of the
	// auto codec, in the branch of the tuning that shares the bytes out.
	const autoShardSize = 128 << 10
	enc := mustNew(t, dataShards, parityShards, WithMaxGoroutines(8)).(*reedSolomon)
	if enc.maxGoroutines <= 1 {
		t.Skipf("the codec holds %d goroutines, so no call is shared out", enc.maxGoroutines)
	}
	auto := mustNew(t, dataShards, parityShards, WithAutoGoroutines(autoShardSize)).(*reedSolomon)
	// The invariant of an auto codec: the whole block over autoBlockFloor is the largest goroutine count
	// the tuning may answer with. A goroutine below that count of block bytes codes bytes the core of
	// its own does not hold. The cap of the kernel family of the codec and a program of one core are
	// the two answers that may still cut the count down.
	want := autoBlockCap(dataShards, parityShards, autoShardSize, auto.kern.spread().goroutineLimit)
	if runtime.GOMAXPROCS(0) < 2 {
		want = 1
	}
	if auto.maxGoroutines != want {
		t.Errorf("a codec of a shard of %d bytes holds %d goroutines, want %d, which is the %d byte block of the shape over the floor of %d bytes",
			autoShardSize, auto.maxGoroutines, want, (dataShards+parityShards)*autoShardSize,
			autoBlockFloor)
	}
	for _, codec := range []*reedSolomon{enc, auto} {
		if codec.maxGoroutines <= 1 {
			if _, ok := codec.splitUpdate(size); ok {
				t.Errorf("an update of %d bytes was shared out, although the codec holds %d goroutines",
					size, codec.maxGoroutines)
			}
			continue
		}
		plain := size / codec.maxGoroutines
		plain = max(plain, codec.minSplitSize)
		if chunk, ok := codec.splitUpdate(size); !ok || chunk != plain {
			t.Errorf("an update of %d bytes codes a range of %d bytes, want the %d the divide of the block leaves",
				size, chunk, plain)
		}
		if chunk, ok := codec.splitRange(size); !ok || chunk != alignUp(plain, codec.roundBytes) {
			t.Errorf("an encode of %d bytes codes a range of %d bytes, want the %d that rounds the divide up to whole %d byte rounds",
				size, chunk, alignUp(plain, codec.roundBytes), codec.roundBytes)
		}
	}
	coded := codedBlock(t, enc, dataShards, parityShards, size, 9)
	// The same update of the same two shards runs twice: once across the ranges of the codec and once
	// by the calling goroutine alone. Both runs have to answer with the same parity.
	changed := block(dataShards, parityShards, size, &xorshift{57})
	one := mustNew(t, dataShards, parityShards, WithMaxGoroutines(1)).(*reedSolomon)
	for _, shard := range []int{0, 3} {
		copy(changed[shard], coded[shard])
		for i := range changed[shard] {
			changed[shard][i] ^= byte(i)
		}
	}
	fresh := cloneShards(coded)
	if err := one.Update(fresh, changed[:dataShards]); err != nil {
		t.Fatalf("Update by one goroutine: %v", err)
	}
	if err := enc.Update(coded, changed[:dataShards]); err != nil {
		t.Fatalf("Update across goroutines: %v", err)
	}
	for p := range parityShards {
		if !bytes.Equal(coded[dataShards+p], fresh[dataShards+p]) {
			t.Errorf("parity shard %d of the split update differs from that of the unsplit one", p)
		}
	}
}

// TestEncodeIdxSharesItsBytesWhereItsKernelCodesThem checks when EncodeIdx hands its bytes to
// goroutines. The invariant is that EncodeIdx shares its bytes only where the codec may start more than
// one goroutine. The shape must have the count of parity shards the generated kernels of the dispatch
// tables code from. The block must be as long as one round of a coding. A block of exactly the byte
// minimum of the codec still starts one goroutine, because a range of its own is a whole call of that
// kernel. An encode of the same length is not shared out at all. The encode cuts its bytes by the rule
// that leaves a block at or below the byte minimum to the calling goroutine.
func TestEncodeIdxSharesItsBytesWhereItsKernelCodesThem(t *testing.T) {
	const dataShards, parityShards, size = 12, 4, 128 << 10
	enc := mustNew(t, dataShards, parityShards, WithMinSplitSize(size)).(*reedSolomon)
	if _, split := enc.splitRange(size); split {
		t.Fatalf("an encode of %d bytes was shared out, although the byte minimum of the codec is %d",
			size, enc.minSplitSize)
	}
	chunk, split := enc.splitIndex(size)
	generated := enc.kern.spread().goroutineLimit > 0
	switch {
	case generated && enc.maxGoroutines > 1 && parityShards >= indexParityMin && size >= enc.codeRound:
		if !split {
			t.Errorf("EncodeIdx kept a block of %d bytes to itself, although %d goroutines are allowed, the shape has %d parity shards and a round of the kernel is %d bytes",
				size, enc.maxGoroutines, parityShards, enc.codeRound)
		}
		if chunk < enc.minSplitSize {
			t.Errorf("EncodeIdx codes a range of %d bytes, below the %d byte minimum of the codec", chunk, enc.minSplitSize)
		}
	case split:
		t.Errorf("EncodeIdx shared its bytes out with %d goroutines, although the kernels of the codec are capped at %d, the shape has %d parity shards and a round of the kernel is %d bytes",
			enc.maxGoroutines, enc.kern.spread().goroutineLimit, parityShards, enc.codeRound)
	}
	// A shape the generated kernels do not code, and a codec that runs one goroutine, both leave the
	// call to the one that made it.
	if _, split := mustNew(t, 4, 2, WithMinSplitSize(size)).(*reedSolomon).splitIndex(size); split {
		t.Errorf("EncodeIdx of a shape of 2 parity shards shared its bytes out, below the %d the generated kernels code from",
			indexParityMin)
	}
	if _, split := mustNew(t, dataShards, parityShards, WithMinSplitSize(size), WithMaxGoroutines(1)).(*reedSolomon).splitIndex(size); split {
		t.Errorf("EncodeIdx shared its bytes out although the codec holds one goroutine")
	}
	// A block shorter than one round of a coding is coded by the calling goroutine.
	if short := enc.codeRound - 1; short > 0 && short < size {
		if _, split := enc.splitIndex(short); split {
			t.Errorf("EncodeIdx shared a block of %d bytes out, below the %d bytes of one round of a coding",
				short, enc.codeRound)
		}
	}
}
