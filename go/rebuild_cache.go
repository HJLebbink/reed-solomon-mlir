package reedsolomon

import (
	"sync"
	"sync/atomic"
)

// The cache of what a codec works out for a pattern of shards.
//
// Two blocks of one shape that lost the same shards need the same inverse of the matrix codec, or the same error
// locator of the Leopard codec of GF(2^8). [WithInversionCache] turns the cache on and off. A cache belongs to one
// codec, because its values follow from the matrix or the shape of that codec.

const (
	// maxCachePatterns is the count of lost shard patterns one cache holds.
	maxCachePatterns = 1024

	// maxCacheBytes is the count of coefficient bytes one cache holds. An inverse of a shape of d data
	// shards is d*d of them. The bound therefore holds 16 inverses of the widest shape, and many
	// thousands of the shapes a storage server uses.
	maxCacheBytes = 1 << 20
)

// patternCache holds the values of one codec by the pattern they were made for.
type patternCache[V any] struct {
	// last is the entry the latest call asked for. The blocks of one object lose the same shards, so a run of
	// rebuilds reads this pointer and takes no lock.
	last atomic.Pointer[patternEntry[V]]
	// mu covers the two fields below it.
	mu      sync.Mutex
	entries map[shardPattern]*patternEntry[V]
	// order holds the key of every entry, oldest first.
	order []shardPattern
	// most is the count of entries the cache keeps.
	most int
}

// patternEntry is the value of one pattern, or the error of the pattern. The first call that asks for the entry
// works the value out, and every other one waits for it.
type patternEntry[V any] struct {
	key   shardPattern
	once  sync.Once
	value V
	err   error
}

// newPatternCache returns the empty cache of a codec whose values take size bytes each.
func newPatternCache[V any](size int) *patternCache[V] {
	return &patternCache[V]{most: max(1, min(maxCachePatterns, maxCacheBytes/size))}
}

// get returns the value of the pattern key, from the cache or from build. A nil cache builds every value.
func (c *patternCache[V]) get(key shardPattern, build func() (V, error)) (V, error) {
	if c == nil {
		return build()
	}
	entry := c.last.Load()
	if entry == nil || entry.key != key {
		entry = c.entry(key)
		c.last.Store(entry)
	}
	entry.once.Do(func() { entry.value, entry.err = build() })
	return entry.value, entry.err
}

// entry returns the entry of the pattern key, a new one where the cache holds none. A full cache drops its oldest
// entry. A call that still holds a dropped entry finishes with it.
func (c *patternCache[V]) entry(key shardPattern) *patternEntry[V] {
	c.mu.Lock()
	defer c.mu.Unlock()
	if held := c.entries[key]; held != nil {
		return held
	}
	if c.entries == nil {
		c.entries = make(map[shardPattern]*patternEntry[V])
	}
	added := &patternEntry[V]{key: key}
	c.entries[key] = added
	c.order = append(c.order, key)
	if len(c.order) > c.most {
		delete(c.entries, c.order[0])
		c.order = c.order[1:]
	}
	return added
}

// shardPattern is a set of shards of one shape, one bit per shard.
type shardPattern [maxShards / 64]uint64

// add puts the shard of the index into the set.
func (p *shardPattern) add(index int) { p[index/64] |= 1 << (index % 64) }
