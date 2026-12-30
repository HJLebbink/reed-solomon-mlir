//go:build !nounsafe && !gccgo && !appengine

package reedsolomon

import "unsafe"

// alignsStart says whether this build puts the start of a shard on an aligned address, which the
// tests of the layout check only where it does.
const alignsStart = true

// alignedHead is the count of bytes to leave between the byte of data at offset at and the byte the
// next shard starts at. That leaves the next shard on an address that is a multiple of [alignStart]
// bytes. The bytes left behind belong to the caller, and no shard of the block reaches them.
func alignedHead(data []byte, at int) int {
	addr := uintptr(unsafe.Pointer(unsafe.SliceData(data))) + uintptr(at)
	if r := addr % uintptr(alignStart); r != 0 {
		return int(uintptr(alignStart) - r)
	}
	return 0
}
