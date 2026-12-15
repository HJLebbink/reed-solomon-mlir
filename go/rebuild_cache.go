package reedsolomon

import "sync"

// The cache of the inverted matrices a rebuild needs.
//
// A rebuild inverts the square matrix whose rows are the coding matrix rows of the shards a reader
// still has. Two blocks of one shape that lost the same shards need the same inverse. The cache of a
// codec therefore keeps the inverses it made, keyed on the shards a rebuild had. A rebuild of a pattern
// the cache knows costs no inversion at all. [WithInversionCache] turns the cache on and off.
//
// A cache belongs to one codec, because its entries are inverses of that codec's matrix. One cache
// serves any number of goroutines: the lock covers the map and the order only, and an entry is read-only
// from the moment it was stored.

// The two bounds of one rebuild cache. A cache that would pass either of them after storing an entry
// drops the entry it stored longest ago until the new entry fits. The cache therefore stays within both
// bounds whenever one entry fits inside them.
const (
	// maxCachePatterns is the count of lost shard patterns one cache holds.
	maxCachePatterns = 1024

	// maxCacheBytes is the count of coefficient bytes one cache holds. An inverse of a shape of d data
	// shards is d*d of them. The bound therefore holds 16 inverses of the widest shape, and many
	// thousands of the shapes a storage server uses.
	maxCacheBytes = 1 << 20
)

// rebuildCache holds the inverted matrices of one codec, keyed on the shard pattern they were made for.
type rebuildCache struct {
	// mu covers every field below it.
	mu sync.Mutex
	// cond wakes the rebuilds that wait for a pattern another goroutine is inverting.
	cond *sync.Cond
	// byKey holds the inverse of every pattern the cache keeps.
	byKey map[string]matrix
	// pending holds the patterns a goroutine has taken the inversion of, which keeps a second goroutine
	// from inverting the same pattern while the first is at work.
	pending map[string]struct{}
	// order holds the key of every entry of byKey, oldest first, which is the order the cache drops
	// entries in when it is over one of its bounds.
	order []string
	// bytes is the coefficient bytes of the entries of byKey.
	bytes int
	// made counts the inversions the codec had to work out for itself, which the tests of the cache
	// read to see whether a rebuild found its inverse already made.
	made int
}

// newRebuildCache returns the empty cache of one codec.
func newRebuildCache() *rebuildCache {
	c := &rebuildCache{
		byKey:   make(map[string]matrix),
		pending: make(map[string]struct{}),
	}
	c.cond = sync.NewCond(&c.mu)
	return c
}

// lookup returns the inverse the cache holds for the pattern key. Where the cache holds none and no
// goroutine has claimed the pattern, lookup claims it for the caller and reports claimed. The caller
// then inverts the pattern, stores the inverse and releases the claim. It releases the claim even when
// the inversion fails. Where another goroutine holds the claim, lookup waits and looks again. lookup
// holds the lock from the read of the cache to the claim. No other goroutine can store or claim the
// pattern in between. So the cache inverts each pattern once.
func (c *rebuildCache) lookup(key string) (inverse matrix, claimed bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for {
		if inverse, stored := c.byKey[key]; stored {
			return inverse, false
		}
		if _, held := c.pending[key]; !held {
			c.pending[key] = struct{}{}
			c.made++
			return nil, true
		}
		c.cond.Wait()
	}
}

// release drops the claim on the pattern key and wakes the rebuilds waiting for it.
func (c *rebuildCache) release(key string) {
	c.mu.Lock()
	delete(c.pending, key)
	c.mu.Unlock()
	c.cond.Broadcast()
}

// store keeps inverse as the inverse of the pattern key and drops the entries that put the cache over
// its bounds, the oldest of them first. The caller keeps a copy of inverse for its own call. That is why
// the cache can hand an entry to every later rebuild of the pattern without one rebuild owning it.
func (c *rebuildCache) store(key string, inverse matrix) {
	size := len(inverse) * len(inverse[0])
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, seen := c.byKey[key]; seen {
		return
	}
	c.byKey[key] = inverse
	c.order = append(c.order, key)
	c.bytes += size
	for len(c.order) > 1 && (len(c.order) > maxCachePatterns || c.bytes > maxCacheBytes) {
		oldest := c.order[0]
		c.order = c.order[1:]
		dropped := c.byKey[oldest]
		delete(c.byKey, oldest)
		c.bytes -= len(dropped) * len(dropped[0])
	}
}

// inversions is the count of matrices this cache made its codec invert, so that a test can tell a
// rebuild that reused an inverse from one that did not.
func (c *rebuildCache) inversions() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.made
}

// patternKey is the key of the shard pattern that valid names: one bit per shard of the shape, set for
// every shard index of valid. The rows a rebuild inverts follow from those indices alone, so two
// rebuilds that ask for the same key always need the same inverse.
func patternKey(totalShards int, valid []int) string {
	var bits [(maxShards + 7) / 8]byte
	for _, index := range valid {
		bits[index/8] |= 1 << (index % 8)
	}
	return string(bits[:(totalShards+7)/8])
}
