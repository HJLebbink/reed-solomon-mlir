package reedsolomon

import (
	"bytes"
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
)

// The options of New that are not about instruction sets. The records of rs_options.bin check their results. These
// tests check what no result shows.

// TestCustomMatrixDecidesOverTheMatrixOptions also changes the rows after New, because the codec must have a copy.
func TestCustomMatrixDecidesOverTheMatrixOptions(t *testing.T) {
	for _, other := range []Option{WithCauchyMatrix(), WithJerasureMatrix(), WithPAR1Matrix(), WithFastOneParityMatrix()} {
		row := []byte{3, 1, 4, 1}
		rs := codecOf(t, mustNew(t, 4, 1, other, WithCustomMatrix([][]byte{row})))
		clear(row)
		if want := []byte{3, 1, 4, 1}; !bytes.Equal(rs.parityCoefs, want) {
			t.Errorf("the codec codes the row %v, want %v", rs.parityCoefs, want)
		}
	}
}

// TestInversionCacheStaysWithinItsBounds rebuilds more different losses than the cache keeps, each twice.
func TestInversionCacheStaysWithinItsBounds(t *testing.T) {
	const data, parity = 12, 4
	enc := codecOf(t, mustNew(t, data, parity))
	coded := codedBlock(t, enc, data, parity, 32, 13)
	var rebuild func(lost []int)
	rebuild = func(lost []int) {
		for range 2 {
			if why := rebuildDiffers(enc, coded, lost...); why != "" {
				t.Fatal(why)
			}
		}
		if len(lost) == parity {
			return
		}
		for next := lost[len(lost)-1] + 1; next < data+parity; next++ {
			rebuild(append(slices.Clone(lost), next))
		}
	}
	for first := range data {
		rebuild([]int{first})
	}
	if held, order := len(enc.cache.entries), len(enc.cache.order); held != maxCachePatterns || order != held {
		t.Errorf("the cache holds %d patterns in an order of %d, and its bound is %d", held, order, maxCachePatterns)
	}
	for key := range enc.cache.entries {
		enc.cache.get(key, func() (matrix, error) {
			t.Error("the cache built a pattern that it holds")
			return nil, nil
		})
	}
	// For the widest shape, the limit of bytes counts and not that of entries.
	if most := newPatternCache[matrix](255 * 255).most; most*255*255 > maxCacheBytes {
		t.Errorf("a cache of 255 data shards keeps %d inverses, above the bound of %d bytes", most, maxCacheBytes)
	}
}

func TestInversionCacheOff(t *testing.T) {
	enc := codecOf(t, mustNew(t, 8, 4, WithInversionCache(false)))
	leo := mustNew(t, 8, 4, WithInversionCache(false), WithLeopardGF(true)).(*leopard[uint8])
	if enc.cache != nil || leo.locators != nil {
		t.Error("the option left a cache on a codec")
	}
	for _, rs := range []Encoder{enc, leo} {
		if why := rebuildDiffers(rs, codedBlock(t, rs, 8, 4, 1024, 5), 2, 7); why != "" {
			t.Error(why)
		}
	}
}

// TestPatternCacheBuildsAPatternOnce asks for the same value from many goroutines at the same time.
func TestPatternCacheBuildsAPatternOnce(t *testing.T) {
	cache := newPatternCache[int](1)
	var builds atomic.Int64
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			got, _ := cache.get(shardPattern{1}, func() (int, error) {
				runtime.Gosched()
				return int(builds.Add(1)), nil
			})
			if got != 1 {
				t.Errorf("a goroutine got the value of build %d, want 1", got)
			}
		})
	}
	wg.Wait()
}

// TestRangesFollowTheTuningOfTheCodec checks how a call is cut into goroutines, for all combinations of the three
// options about it: no range is shorter than the minimum, an encode gets whole passes, the limits of the codec and of
// the kernels hold, and WithAutoGoroutines leaves each goroutine autoBlockFloor bytes unless a minimum is set.
func TestRangesFollowTheTuningOfTheCodec(t *testing.T) {
	for _, shape := range [][2]int{{1, 1}, {4, 2}, {8, 4}, {12, 4}, {12, 6}} {
		total := shape[0] + shape[1]
		for _, most := range []int{0, 1, 2, 8, 384} {
			for _, minimum := range []int{0, 1 << 10, 64 << 10, math.MaxInt} {
				for _, auto := range []int{0, 2, 16384, 87382, 1 << 20} {
					enc := codecOf(t, mustNew(t, shape[0], shape[1], WithMaxGoroutines(most), WithMinSplitSize(minimum),
						WithAutoGoroutines(auto)))
					what := fmt.Sprintf("%v with %d goroutines, a minimum of %d and shards of %d", shape, most, minimum, auto)
					limit := enc.kern.spread().goroutineLimit
					if limit > 0 && enc.maxGoroutines > limit || auto == 0 && most > 0 && enc.maxGoroutines > most ||
						minimum > 0 && enc.minSplitSize != minimum || enc.minSplitSize < minSplitFloor {
						t.Errorf("%s: the codec holds %d goroutines and a minimum of %d", what, enc.maxGoroutines, enc.minSplitSize)
					}
					if auto > 0 && minimum == 0 && enc.maxGoroutines > max(1, total*auto/autoBlockFloor) {
						t.Errorf("%s: %d goroutines get less than the floor of the block", what, enc.maxGoroutines)
					}
					for _, size := range []int{0, 1, 1024, 4096, 87382, 1 << 20} {
						update, encode := enc.splitUpdate(size), enc.splitRange(size)
						if enc.maxGoroutines == 1 || size <= enc.minSplitSize {
							if update < size || encode < size {
								t.Errorf("%s: a call over %d bytes is shared out", what, size)
							}
							continue
						}
						if update != max(ceilDiv(size, enc.maxGoroutines), enc.minSplitSize) ||
							encode != alignUp(update, enc.roundBytes) || ceilDiv(size, update) > enc.maxGoroutines {
							t.Errorf("%s: %d bytes are cut into ranges of %d and %d", what, size, update, encode)
						}
					}
				}
			}
		}
	}
}

// TestAutoGoroutinesFollowTheMinimum checks the block of MinIO: 1 MiB stays on one goroutine unless a minimum asks for
// more.
func TestAutoGoroutinesFollowTheMinimum(t *testing.T) {
	if runtime.GOMAXPROCS(0) < 2 {
		t.Skip("one core codes every call")
	}
	const size = 1 << 17
	if got := codecOf(t, mustNew(t, 8, 4, WithAutoGoroutines(size))).maxGoroutines; got != 1 {
		t.Errorf("the block is shared out over %d goroutines", got)
	}
	enc := codecOf(t, mustNew(t, 8, 4, WithAutoGoroutines(size), WithMinSplitSize(16<<10)))
	if enc.splitRange(size) >= size {
		t.Error("the byte minimum leaves the block on one goroutine")
	}
}

// TestEncodeIdxSharesItsBytesFromThreeParityShardsOn checks when EncodeIdx starts goroutines.
func TestEncodeIdxSharesItsBytesFromThreeParityShardsOn(t *testing.T) {
	const size = 4 << 20
	enc := codecOf(t, mustNew(t, 8, 4, WithMaxGoroutines(4)))
	generated := enc.kern.spread().goroutineLimit > 0
	if shared := enc.splitIndex(size) < size; shared != generated {
		t.Errorf("a call over %d bytes is shared out: %t", size, shared)
	}
	if enc.splitIndex(enc.codeRound-1) < enc.codeRound-1 {
		t.Errorf("a call below one round of %d bytes is shared out", enc.codeRound)
	}
	if codecOf(t, mustNew(t, 8, 2, WithMaxGoroutines(4))).splitIndex(size) < size {
		t.Error("a call of two parity shards is shared out")
	}
}

// TestGoroutinesWriteTheBytesOfOneGoroutine uses a length whose last range is shorter than the others.
func TestGoroutinesWriteTheBytesOfOneGoroutine(t *testing.T) {
	const data, parity, size = 12, 4, 87382
	plain := mustNew(t, data, parity, WithMaxGoroutines(1))
	coded := codedBlock(t, plain, data, parity, size, 9)
	other := codedBlock(t, plain, data, parity, size, 57)
	for _, opts := range [][]Option{{WithMaxGoroutines(8), WithMinSplitSize(1000)}, {WithMinSplitSize(math.MaxInt)}} {
		spread := mustNew(t, data, parity, opts...)
		if got := codedBlock(t, spread, data, parity, size, 9); !slices.EqualFunc(got, coded, bytes.Equal) {
			t.Error("Encode differs")
		}
		if ok, err := spread.Verify(coded); !ok || err != nil {
			t.Errorf("Verify answered %v, %v", ok, err)
		}
		if why := rebuildDiffers(spread, coded, 0, 3, data); why != "" {
			t.Error(why)
		}
		sum := AllocAligned(parity, size)
		for i := range data {
			if err := spread.EncodeIdx(coded[i], i, sum); err != nil {
				t.Fatal(err)
			}
		}
		if !slices.EqualFunc(sum, coded[data:], bytes.Equal) {
			t.Error("EncodeIdx differs")
		}
		shards, changed := cloneShards(coded), make([][]byte, data)
		copy(changed[2:], cloneShards(other[2:data]))
		want := append(slices.Clone(coded[:2]), cloneShards(other[2:])...)
		if err := plain.Encode(want); err != nil {
			t.Fatal(err)
		}
		if err := spread.Update(shards, changed); err != nil {
			t.Fatal(err)
		}
		if !slices.EqualFunc(shards[data:], want[data:], bytes.Equal) {
			t.Error("Update differs")
		}
	}
}
