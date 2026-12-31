package reedsolomon

import (
	"sync"
	"sync/atomic"
)

// The blocks of an object usually lose the same shards, because the same drives are missing. A codec therefore keeps
// what it computed for a set of shards: the inverted matrix, or the error locator of a Leopard codec.

const (
	maxCachePatterns = 1024

	// maxCacheBytes leaves room for 16 matrices of the widest shape, and for 1024 of any shape that MinIO uses.
	maxCacheBytes = 1 << 20
)

type patternCache[V any] struct {
	// last is the entry of the latest call. Rebuilds after the same loss find it without the lock.
	last atomic.Pointer[patternEntry[V]]
	// mu guards entries and order.
	mu      sync.Mutex
	entries map[shardPattern]*patternEntry[V]
	// order holds the keys, oldest first.
	order []shardPattern
	// most is the largest count of entries.
	most int
}

// patternEntry holds a value or an error. The first call computes it, and calls that come meanwhile wait for it.
type patternEntry[V any] struct {
	key   shardPattern
	once  sync.Once
	value V
	err   error
}

// newPatternCache returns a cache for values of size bytes.
func newPatternCache[V any](size int) *patternCache[V] {
	return &patternCache[V]{most: max(1, min(maxCachePatterns, maxCacheBytes/size))}
}

// get returns the value for key, and calls build when the cache does not have it. A nil cache always calls build.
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

// entry returns the entry for key and adds it where it is missing. Dropping an entry does not disturb a call that still
// uses it.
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

// shardPattern is a set of shards, one bit each.
type shardPattern [maxShards / 64]uint64

func (p *shardPattern) add(index int) { p[index/64] |= 1 << (index % 64) }
