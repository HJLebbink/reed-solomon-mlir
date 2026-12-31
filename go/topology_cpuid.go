package reedsolomon

import (
	"cmp"
	"encoding/binary"
)

// The reader of the CPUID leaves is a parameter, so that a test can describe any CPU. The leaves are those of the
// manuals of Intel and AMD.

// cpuIDReader returns the four registers of a CPUID leaf and its subleaf.
type cpuIDReader func(leaf, sub uint32) (eax, ebx, ecx, edx uint32)

const (
	cpuidLeafMax       = 0x00       // the largest leaf, and the name of the maker
	cpuidLeafHints     = 0x01       // feature bits, the CPU family, and the hardware threads of the package
	cpuidLeafCache     = 0x04       // Intel: one cache per subleaf
	cpuidLeafSMT       = 0x0b       // the threads of a core, and in subleaf 1 those of the package
	cpuidLeafExtMax    = 0x80000000 // the largest extended leaf
	cpuidLeafExtHints  = 0x80000001 // feature bits
	cpuidLeafAMDInst   = 0x80000005 // AMD: the first level data cache in KiB
	cpuidLeafAMDExt    = 0x80000006 // AMD: the second level cache in KiB
	cpuidLeafAMDCore   = 0x80000008 // AMD: the cores of the package
	cpuidLeafAMDCache  = 0x8000001d // AMD: one cache per subleaf, as in cpuidLeafCache
	cpuidLeafAMDThread = 0x8000001e // AMD: the threads of a core

	cpuidBitHTT    = 1 << 28 // in EDX of cpuidLeafHints: the package can have several hardware threads
	cpuidBitTOPEXT = 1 << 22 // in ECX of cpuidLeafExtHints: the CPU has cpuidLeafAMDCache

	cpuidCacheData   = 1 // the kind of a data cache, in contrast to one for instructions or for both
	cpuidCacheLevel1 = 1
	cpuidCacheLevel2 = 2

	// cpuidAMDThreadFamily is the first AMD family (Zen) with cpuidLeafAMDThread.
	cpuidAMDThreadFamily = 23

	// cpuidCacheEntries ends the walk over the caches on a hypervisor that answers every subleaf with the same cache.
	cpuidCacheEntries = 256
)

// topologyFromCPUID describes the machine behind read.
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
		// Upstream reads no thread count of a Hygon CPU. A largest leaf of 0 has the same effect.
		return cpuIDAMD(read, 0)
	}
	return cpuTopology{threadsPerCore: 1}
}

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
	// Where the CPU has this leaf, its sizes replace the two above.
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

// cpuIDCacheWalk returns the sizes of the first level data cache and of the second level cache, or unknownCache.
// lineMask selects the field with the line size, which AMD and Intel give different widths.
func cpuIDCacheWalk(read cpuIDReader, leaf uint32, lineMask uint32) (l1Data int, l2 int) {
	for sub := range uint32(cpuidCacheEntries) {
		eax, ebx, ecx, _ := read(leaf, sub)
		kind := eax & 0xf
		if kind == 0 {
			break
		}
		// line size * partitions * ways * sets, each stored as one less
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
