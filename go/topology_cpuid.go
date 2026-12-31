package reedsolomon

import (
	"cmp"
	"encoding/binary"
)

// This file reads the four numbers of the machine that [reedSolomon.tune] cuts its bytes with from the
// leaves of the CPUID instruction. The numbers are the ones upstream reads on the same processor, so a
// caller that moves between this package and upstream cuts a block into the same ranges.
//
// The reader of the leaves is an argument. A test can therefore check the reading of the answers of any CPU
// on any machine.

// cpuIDReader runs CPUID with one leaf and one subleaf and returns the four registers of the answer.
type cpuIDReader func(leaf, sub uint32) (eax, ebx, ecx, edx uint32)

// The leaves and the bits inside them that the four numbers come from.
const (
	cpuidLeafMax       = 0x00       // EAX is the largest leaf, and the other registers name the maker
	cpuidLeafHints     = 0x01       // feature bits, the family, and the hardware threads of the package
	cpuidLeafCache     = 0x04       // Intel: one cache per subleaf
	cpuidLeafSMT       = 0x0b       // the threads of a core, and in subleaf 1 the logical cores
	cpuidLeafExtMax    = 0x80000000 // EAX is the largest extended leaf
	cpuidLeafExtHints  = 0x80000001 // feature bits of the extended leaves
	cpuidLeafAMDInst   = 0x80000005 // AMD: the KiB of the level one data cache
	cpuidLeafAMDExt    = 0x80000006 // AMD: the KiB of the level two cache
	cpuidLeafAMDCore   = 0x80000008 // AMD: the cores of the package
	cpuidLeafAMDCache  = 0x8000001d // AMD: one cache per subleaf, in the form of cpuidLeafCache
	cpuidLeafAMDThread = 0x8000001e // AMD: the threads of a core

	cpuidBitHTT    = 1 << 28 // EDX of cpuidLeafHints: hyperthreading, which gates the thread counts
	cpuidBitTOPEXT = 1 << 22 // ECX of cpuidLeafExtHints: the CPU answers cpuidLeafAMDCache

	cpuidCacheData   = 1 // the kind of a cache that holds data alone
	cpuidCacheLevel1 = 1
	cpuidCacheLevel2 = 2

	// cpuidAMDThreadFamily is the first AMD family that names the threads of a core in cpuidLeafAMDThread.
	cpuidAMDThreadFamily = 23

	// cpuidCacheEntries bounds the walk over the subleaves of a cache leaf. A hypervisor that ignores the
	// subleaf repeats one entry without end.
	cpuidCacheEntries = 256
)

// topologyFromCPUID is the four numbers of the machine that the given reader of the CPUID leaves describes.
func topologyFromCPUID(read cpuIDReader) cpuTopology {
	maxLeaf, ebx, ecx, edx := read(cpuidLeafMax, 0)
	var maker []byte
	for _, word := range []uint32{ebx, edx, ecx} {
		maker = binary.LittleEndian.AppendUint32(maker, word)
	}
	switch string(maker) {
	case "GenuineIntel":
		return cpuIDIntel(read, maxLeaf)
	case "AuthenticAMD":
		return cpuIDAMD(read, maxLeaf)
	case "HygonGenuine":
		// Upstream reads no thread count of a Hygon CPU, which a largest leaf of zero also gives.
		return cpuIDAMD(read, 0)
	}
	return cpuTopology{threadsPerCore: 1}
}

// cpuIDIntel is the four numbers of an Intel CPU. Below cpuidLeafSMT, the CPU gives the threads and the cores
// of the package.
func cpuIDIntel(read cpuIDReader, maxLeaf uint32) cpuTopology {
	t := cpuTopology{threadsPerCore: 1}
	if maxLeaf >= cpuidLeafCache {
		t.l1Data, t.l2 = cpuIDCacheWalk(read, cpuidLeafCache, 0xfff)
	}
	_, threads, _, hints := read(cpuidLeafHints, 0)
	logical := int(threads >> 16 & 0xff)
	switch {
	case maxLeaf >= cpuidLeafSMT:
		_, shared, _, _ := read(cpuidLeafSMT, 0)
		t.threadsPerCore = max(int(shared&0xffff), 1)
		_, all, _, _ := read(cpuidLeafSMT, 1)
		logical = int(all & 0xffff)
	case maxLeaf >= cpuidLeafCache && hints&cpuidBitHTT != 0:
		cores, _, _, _ := read(cpuidLeafCache, 0)
		t.threadsPerCore = max(logical/(int(cores>>26)+1), 1)
	}
	t.physicalCores = logical / t.threadsPerCore
	return t
}

// cpuIDAMD is the four numbers of an AMD CPU.
func cpuIDAMD(read cpuIDReader, maxLeaf uint32) cpuTopology {
	t := cpuTopology{threadsPerCore: 1}
	maxExt, _, _, _ := read(cpuidLeafExtMax, 0)
	if maxExt >= cpuidLeafAMDInst {
		_, _, ecx, _ := read(cpuidLeafAMDInst, 0)
		t.l1Data = int(ecx>>24) << 10
	}
	if maxExt >= cpuidLeafAMDExt {
		_, _, ecx, _ := read(cpuidLeafAMDExt, 0)
		t.l2 = int(ecx>>16) << 10
	}
	// An entry of the topology leaf says more about a level than the two fields above do.
	if _, _, ecx, _ := read(cpuidLeafExtHints, 0); maxExt >= cpuidLeafAMDCache && ecx&cpuidBitTOPEXT != 0 {
		l1Data, l2 := cpuIDCacheWalk(read, cpuidLeafAMDCache, 0x7ff)
		t.l1Data, t.l2 = cmp.Or(l1Data, t.l1Data), cmp.Or(l2, t.l2)
	}

	signature, threads, _, hints := read(cpuidLeafHints, 0)
	family := signature >> 8 & 0xf
	if family == 0xf {
		family += signature >> 20 & 0xff
	}
	if maxLeaf >= cpuidLeafSMT {
		_, shared, _, _ := read(cpuidLeafSMT, 0)
		switch {
		case shared&0xffff != 0:
			t.threadsPerCore = int(shared & 0xffff)
		case hints&cpuidBitHTT == 0 || family < cpuidAMDThreadFamily:
		case maxExt >= cpuidLeafAMDThread:
			_, ebx, _, _ := read(cpuidLeafAMDThread, 0)
			t.threadsPerCore = int(ebx>>8&0xff) + 1
		default:
			t.threadsPerCore = 2
		}
	}
	logical := int(threads >> 16 & 0xff)
	t.physicalCores = logical / t.threadsPerCore
	if logical == 0 && maxExt >= cpuidLeafAMDCore {
		if _, _, ecx, _ := read(cpuidLeafAMDCore, 0); ecx&0xff != 0 {
			t.physicalCores = int(ecx&0xff) + 1
		}
	}
	return t
}

// cpuIDCacheWalk is the bytes of the level one data cache and the level two cache that the subleaves of leaf
// describe, one cache each. lineMask selects the bytes of one line. The walk ends at the first entry that
// names no kind of cache, and a level that no entry describes is [unknownCache].
func cpuIDCacheWalk(read cpuIDReader, leaf uint32, lineMask uint32) (l1Data int, l2 int) {
	for sub := range uint32(cpuidCacheEntries) {
		eax, ebx, ecx, _ := read(leaf, sub)
		kind := eax & 0xf
		if kind == 0 {
			break
		}
		// line size, partitions, ways and sets
		size := (int(ebx&lineMask) + 1) * (int(ebx>>12&0x3ff) + 1) * (int(ebx>>22) + 1) * (int(ecx) + 1)
		switch level := eax >> 5 & 7; {
		case level == cpuidCacheLevel1 && kind == cpuidCacheData:
			l1Data = size
		case level == cpuidCacheLevel2:
			l2 = size
		}
	}
	return l1Data, l2
}
