package reedsolomon

// This file reads the four numbers of the machine that [reedSolomon.tune] cuts its bytes with from the
// leaves of the CPUID instruction. An Intel CPU and an AMD CPU both answer the two caches of a core and
// the shape of its threads from that instruction. One route therefore serves every system that runs x86
// code, and Linux needs no route of its own. The numbers are the ones upstream reads on the same
// processor. A caller that moves between this package and upstream therefore cuts a block into the same
// ranges.
//
// A CPU that has no leaf for a number leaves that number unknown. The tuning of a call then works with
// the fixed size the tuning holds for that number. The sizes are held as the instruction gives them, so
// an answer of zero stays zero here. A CPU that describes its caches without naming a size for one level
// produces such a zero. Both zero and [unknownCache] send the tuning to its fallback size.
//
// The reader of the leaves is an argument. A test can therefore hand the answers of a CPU the test wrote
// out and check the reading of those answers on any machine. Only the x86 probe hands the instruction.

// cpuIDReader runs CPUID with one leaf and one subleaf and returns the four registers of the answer.
type cpuIDReader func(leaf, sub uint32) (eax, ebx, ecx, edx uint32)

// The leaves and the bits inside them that the four numbers come from.
const (
	// cpuidLeafMax is the leaf that reports the largest leaf the CPU answers, and whose answer holds
	// the twelve bytes of the maker of the CPU.
	cpuidLeafMax = 0x00

	// cpuidLeafHints is the leaf with the feature bits of the base instruction set. Its EBX names the
	// hardware threads of the package and its EDX reports the hyperthreading bit.
	cpuidLeafHints = 0x01

	// cpuidLeafCache is the structured cache leaf of an Intel CPU, whose subleaves describe one cache
	// each.
	cpuidLeafCache = 0x04

	// cpuidLeafSMT is the extended topology leaf of an Intel CPU. Subleaf 0 of the leaf counts the
	// threads of one core, and subleaf 1 counts the logical cores of the package.
	cpuidLeafSMT = 0x0b

	// cpuidLeafExtMax is the leaf that reports the largest extended leaf the CPU answers.
	cpuidLeafExtMax = 0x80000000

	// cpuidLeafExtHints is the first extended leaf, whose ECX reports the topology extension bit.
	cpuidLeafExtHints = 0x80000001

	// cpuidLeafAMDInst is the extended leaf of an AMD CPU whose ECX names the bytes of the level one
	// data cache in its top byte, counted in kibibytes.
	cpuidLeafAMDInst = 0x80000005

	// cpuidLeafAMDExt is the extended leaf of an AMD CPU whose ECX names the bytes of the level two
	// cache, counted in kibibytes.
	cpuidLeafAMDExt = 0x80000006

	// cpuidLeafAMDCore is the extended leaf of an AMD CPU whose ECX counts the cores of the package
	// where the thread counts of the other leaves leave the count unreached.
	cpuidLeafAMDCore = 0x80000008

	// cpuidLeafAMDCache is the extended topology cache leaf of an AMD CPU, whose subleaves describe one
	// cache each in the form of the structured cache leaf.
	cpuidLeafAMDCache = 0x8000001d

	// cpuidLeafAMDThread is the extended topology core leaf of an AMD CPU, whose EBX counts the threads
	// that share one of its cores.
	cpuidLeafAMDThread = 0x8000001e

	// cpuidBitHTT is the bit of leaf 1 EDX that reports hyperthreading, which both makers gate their
	// thread counts on.
	cpuidBitHTT = 1 << 28

	// cpuidBitTOPEXT is the bit of the extended hints leaf that says the CPU describes its caches in
	// the extended topology cache leaf.
	cpuidBitTOPEXT = 1 << 22

	// cpuidBaseFamilyExt is the base family whose members add the extended family field to reach their
	// family. Both makers use that base family for every CPU past the first families of their own.
	cpuidBaseFamilyExt = 0xf

	// cpuidAMDThreadFamily is the first AMD family that names the threads of a core in the extended
	// core leaves. The thread count of those leaves is gated on that family.
	cpuidAMDThreadFamily = 23

	// cpuidCacheData is the kind a cache entry has where the cache holds the data of a core.
	cpuidCacheData = 1

	// cpuidCacheLevel1 and cpuidCacheLevel2 are the two levels of a cache entry that the tuning reads.
	cpuidCacheLevel1 = 1
	cpuidCacheLevel2 = 2

	// cpuidIntelLineMask and cpuidAMDLineMask select the bytes of one cache line out of EBX of a cache
	// entry, which the two makers hold in different widths of the same field.
	cpuidIntelLineMask = 0xfff
	cpuidAMDLineMask   = 0x7ff

	// cpuidKibibyte turns the count of kibibytes that an extended cache leaf names into bytes.
	cpuidKibibyte = 1024

	// cpuidCacheEntries is the count of subleaves a walk of a cache leaf covers. The walk ends at the
	// first entry that names no kind of cache, which is how a CPU says it described them all. The bound
	// ends the walk where an answer keeps repeating the entry the answer already gave. A hypervisor that
	// ignores the subleaf does that, and no CPU that follows its specification does.
	cpuidCacheEntries = 256
)

// cpuIDVendor is the maker of an x86 CPU, which decides the leaves that the four numbers come from.
type cpuIDVendor int8

const (
	// cpuIDVendorOther is a maker whose leaves the probe does not read, which leaves every number
	// unknown and the cores of the package uncounted.
	cpuIDVendorOther cpuIDVendor = iota
	cpuIDVendorIntel
	cpuIDVendorAMD
	cpuIDVendorHygon
)

// topologyFromCPUID is the four numbers of the machine that the given reader of the CPUID leaves
// describes. The four numbers are:
//
//   - the bytes of the level one data cache of a core.
//   - the bytes of the level two cache of that core.
//   - the count of hardware threads that share one core.
//   - the count of cores of the package.
func topologyFromCPUID(read cpuIDReader) cpuTopology {
	maxLeaf, _, _, _ := read(cpuidLeafMax, 0)
	vend := cpuIDVendorOf(read)
	l1Data, l2 := cpuIDCacheSizes(read, maxLeaf, vend)
	return cpuTopology{
		l1Data:         l1Data,
		l2:             l2,
		threadsPerCore: cpuIDThreadsPerCore(read, maxLeaf, vend),
		physicalCores:  cpuIDCoreCount(read, maxLeaf, vend),
	}
}

// cpuIDVendorOf is the maker of the CPU that the given reader describes. The twelve bytes of the name
// come from three registers of the first leaf, in the order that puts them next to each other.
func cpuIDVendorOf(read cpuIDReader) cpuIDVendor {
	_, ebx, ecx, edx := read(cpuidLeafMax, 0)
	var name [12]byte
	putCPUIDWord(name[0:4], ebx)
	putCPUIDWord(name[4:8], edx)
	putCPUIDWord(name[8:12], ecx)
	switch string(name[:]) {
	case "GenuineIntel":
		return cpuIDVendorIntel
	case "AuthenticAMD":
		return cpuIDVendorAMD
	case "HygonGenuine":
		return cpuIDVendorHygon
	}
	return cpuIDVendorOther
}

// putCPUIDWord writes the four bytes of one register into buf, lowest byte first.
func putCPUIDWord(buf []byte, reg uint32) {
	buf[0] = byte(reg)
	buf[1] = byte(reg >> 8)
	buf[2] = byte(reg >> 16)
	buf[3] = byte(reg >> 24)
}

// cpuIDCacheSizes is the bytes of the level one data cache and the level two cache of one core of the
// CPU that the given reader describes. maxLeaf is the largest leaf the CPU answers and vend its maker.
// A maker whose leaves the probe does not read, and a CPU whose leaves for the caches are missing,
// leave their number [unknownCache].
func cpuIDCacheSizes(read cpuIDReader, maxLeaf uint32, vend cpuIDVendor) (l1Data int, l2 int) {
	switch vend {
	case cpuIDVendorIntel:
		if maxLeaf < cpuidLeafCache {
			return unknownCache, unknownCache
		}
		// An entry of the leaf names no size for a level that no entry of it describes, which is the
		// answer the probe keeps for such a level.
		return cpuIDCacheWalk(read, cpuidLeafCache, cpuidIntelLineMask)
	case cpuIDVendorAMD, cpuIDVendorHygon:
		l1Data, l2 = unknownCache, unknownCache
		maxExt, _, _, _ := read(cpuidLeafExtMax, 0)
		if maxExt < cpuidLeafAMDInst {
			return l1Data, l2
		}
		// The two extended leaves name the two sizes in kibibytes, one field each.
		_, _, ecx, _ := read(cpuidLeafAMDInst, 0)
		l1Data = int((ecx>>24)&0xff) * cpuidKibibyte
		if maxExt < cpuidLeafAMDExt {
			return l1Data, l2
		}
		_, _, ecx, _ = read(cpuidLeafAMDExt, 0)
		l2 = int((ecx>>16)&0xffff) * cpuidKibibyte
		// A CPU with the topology extension describes the same caches again, entry by entry. The entry
		// of a level says more about that level than the two fields above do.
		if maxExt < cpuidLeafAMDCache || !cpuIDHasTopology(read, maxExt) {
			return l1Data, l2
		}
		walkL1, walkL2 := cpuIDCacheWalk(read, cpuidLeafAMDCache, cpuidAMDLineMask)
		if walkL1 > 0 {
			l1Data = walkL1
		}
		if walkL2 > 0 {
			l2 = walkL2
		}
		return l1Data, l2
	}
	return unknownCache, unknownCache
}

// cpuIDHasTopology reports whether the CPU that the given reader describes answers the extended
// topology cache leaf, which it advertises with a bit of the extended hints leaf. maxExt is the largest
// extended leaf the CPU answers.
func cpuIDHasTopology(read cpuIDReader, maxExt uint32) bool {
	if maxExt < cpuidLeafExtHints {
		return false
	}
	_, _, ecx, _ := read(cpuidLeafExtHints, 0)
	return ecx&cpuidBitTOPEXT != 0
}

// cpuIDCacheWalk is the bytes of the level one data cache and the level two cache of the cache entries
// that leaf names under its subleaves. lineMask selects the bytes of one line out of the entry. The walk
// covers [cpuidCacheEntries] subleaves and ends at the first entry that names no kind of cache. A level
// that no entry of the walk describes answers zero.
func cpuIDCacheWalk(read cpuIDReader, leaf uint32, lineMask uint32) (l1Data int, l2 int) {
	for sub := uint32(0); sub < cpuidCacheEntries; sub++ {
		eax, ebx, ecx, _ := read(leaf, sub)
		kind := eax & 0xf
		if kind == 0 {
			break
		}
		line := int(ebx&lineMask) + 1
		partitions := int((ebx>>12)&0x3ff) + 1
		ways := int((ebx>>22)&0x3ff) + 1
		sets := int(ecx) + 1
		size := line * partitions * ways * sets
		switch (eax >> 5) & 7 {
		case cpuidCacheLevel1:
			// The entry of a level one cache that holds the instructions of a core says nothing about
			// the data cache. The same holds for an entry of both kinds. Only a data entry moves the
			// number.
			if kind == cpuidCacheData {
				l1Data = size
			}
		case cpuidCacheLevel2:
			l2 = size
		}
	}
	return l1Data, l2
}

// cpuIDThreadsPerCore is the count of hardware threads that share one core of the CPU that the given
// reader describes, at least one. maxLeaf is the largest leaf the CPU answers and vend its maker.
func cpuIDThreadsPerCore(read cpuIDReader, maxLeaf uint32, vend cpuIDVendor) int {
	if maxLeaf < cpuidLeafCache || (vend != cpuIDVendorIntel && vend != cpuIDVendorAMD) {
		return 1
	}
	if maxLeaf < cpuidLeafSMT {
		// Below the topology leaf, only an Intel CPU reports the split. That CPU reports it as the count
		// of threads of the package over the count of cores of the package.
		if vend != cpuIDVendorIntel {
			return 1
		}
		_, ebx, _, edx := read(cpuidLeafHints, 0)
		if edx&cpuidBitHTT == 0 {
			return 1
		}
		threads := (ebx >> 16) & 0xff
		if threads <= 1 {
			return 1
		}
		cacheEAX, _, _, _ := read(cpuidLeafCache, 0)
		if cores := (cacheEAX >> 26) + 1; cores > 0 {
			return int(threads) / int(cores)
		}
		return 1
	}
	_, ebx, _, _ := read(cpuidLeafSMT, 0)
	if ebx&0xffff != 0 {
		return int(ebx & 0xffff)
	}
	// An AMD CPU of the extended core families answers the topology leaf with nothing in it. Such a CPU
	// names the threads of a core in the extended topology core leaf instead.
	if vend == cpuIDVendorAMD && cpuIDMayShareCore(read, maxLeaf) {
		maxExt, _, _, _ := read(cpuidLeafExtMax, 0)
		if maxExt >= cpuidLeafAMDThread {
			_, ebx, _, _ := read(cpuidLeafAMDThread, 0)
			return int((ebx>>8)&0xff) + 1
		}
		return 2
	}
	return 1
}

// cpuIDMayShareCore reports whether the CPU that the given reader describes is an AMD CPU whose
// hyperthreading bit is set and whose family reaches [cpuidAMDThreadFamily]. The thread count of the
// extended core leaves is gated on these conditions.
func cpuIDMayShareCore(read cpuIDReader, maxLeaf uint32) bool {
	family := cpuIDFamily(read, maxLeaf)
	_, _, _, edx := read(cpuidLeafHints, 0)
	return edx&cpuidBitHTT != 0 && family >= cpuidAMDThreadFamily
}

// cpuIDFamily is the family that the CPU that the given reader describes reports, which extends the
// four bits of its base family for the CPUs that need the extension.
func cpuIDFamily(read cpuIDReader, maxLeaf uint32) int {
	if maxLeaf < cpuidLeafHints {
		return 0
	}
	eax, _, _, _ := read(cpuidLeafHints, 0)
	family := int((eax >> 8) & 0xf)
	if family == cpuidBaseFamilyExt {
		family += int((eax >> 20) & 0xff)
	}
	return family
}

// cpuIDCoreCount is the count of cores of the package of the CPU that the given reader describes, or
// zero where its leaves leave the count unreached. maxLeaf is the largest leaf the CPU answers and vend
// its maker.
func cpuIDCoreCount(read cpuIDReader, maxLeaf uint32, vend cpuIDVendor) int {
	var logical int
	switch vend {
	case cpuIDVendorIntel:
		logical = cpuIDLogicalCount(read, maxLeaf, vend)
		if cores := cpuIDThreadsPerCore(read, maxLeaf, vend); logical > 0 && cores > 0 {
			return logical / cores
		}
		return 0
	case cpuIDVendorAMD, cpuIDVendorHygon:
		logical = cpuIDLogicalCount(read, maxLeaf, vend)
		cores := cpuIDThreadsPerCore(read, maxLeaf, vend)
		if logical > 0 && cores > 0 {
			return logical / cores
		}
		// Where the thread counts of the other leaves leave the count unreached, the extended core
		// leaf names the cores of the package, one below the count it holds.
		maxExt, _, _, _ := read(cpuidLeafExtMax, 0)
		if maxExt >= cpuidLeafAMDCore {
			_, _, ecx, _ := read(cpuidLeafAMDCore, 0)
			if counted := int(ecx & 0xff); counted > 0 {
				return counted + 1
			}
		}
	}
	return 0
}

// cpuIDLogicalCount is the count of logical cores that the CPU that the given reader describes reports
// for its package. maxLeaf is the largest leaf the CPU answers and vend its maker.
func cpuIDLogicalCount(read cpuIDReader, maxLeaf uint32, vend cpuIDVendor) int {
	switch vend {
	case cpuIDVendorIntel:
		if maxLeaf < cpuidLeafSMT {
			if maxLeaf < cpuidLeafHints {
				return 0
			}
			_, ebx, _, _ := read(cpuidLeafHints, 0)
			return int((ebx >> 16) & 0xff)
		}
		_, ebx, _, _ := read(cpuidLeafSMT, 1)
		return int(ebx & 0xffff)
	case cpuIDVendorAMD, cpuIDVendorHygon:
		_, ebx, _, _ := read(cpuidLeafHints, 0)
		return int((ebx >> 16) & 0xff)
	}
	return 0
}
