//go:build nounsafe || gccgo || appengine

package reedsolomon

// alignsStart says whether this build puts the start of a shard on an aligned address, which the
// tests of the layout check only where it does. This build carries the "nounsafe" tag, so it cannot read
// the address of a slice and the shards get the alignment the allocator happened to give them.
const alignsStart = false

// alignedHead is the count of bytes to leave between the byte of data at offset at and the byte the
// next shard starts at. The count is meant to put the next shard on an aligned address. This build
// cannot read the address of a slice, so it promises no address, and the answer is none: every
// shard keeps the position the buffer gives it. The layout that asks for the answer,
// [reedSolomon.Split] laying a block of shards apart, is the same layout this build leaves out for
// that reason.
func alignedHead(data []byte, at int) int {
	return 0
}
