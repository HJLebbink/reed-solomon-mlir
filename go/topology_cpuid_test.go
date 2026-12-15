package reedsolomon

import "testing"

// This file checks the reading of the CPUID leaves against machines the test describes in code. The
// reading of the leaves needs the CPUID instruction, so it normally runs on x86 code only. A mock CPU
// hands the leaf answers instead, so this file checks the four numbers of an Intel CPU and of an AMD CPU
// on any machine. Each case names the leaves that the mock CPU answers and the four numbers those leaves
// add up to.

// cpuIDRegs is the four registers that one leaf and subleaf answer with.
type cpuIDRegs struct {
	eax, ebx, ecx, edx uint32
}

// cpuIDCacheEntry is one entry of a cache leaf. The entry names the kind of cache and the level of the
// cache. The other fields give the bytes of one line, the count of partitions, the ways of associativity
// and the count of sets. The probe multiplies the four counts to the bytes of the cache. cores is the
// count of cores of the package that the CPU names beside the cache. Only the first entry of an Intel
// cache leaf carries cores, and only the route below the topology leaf reads the field.
type cpuIDCacheEntry struct {
	kind, level uint32
	line        uint32
	partitions  uint32
	ways        uint32
	sets        uint32
	cores       uint32
}

// eax is the first register of the entry. The kind of cache sits in the four low bits. The level sits
// above the kind, and the count of cores of the package fills the top bits.
func (e cpuIDCacheEntry) eax() uint32 {
	reg := e.kind | ((e.level & 7) << 5)
	if e.cores > 0 {
		reg |= ((e.cores - 1) & 0x3f) << 26
	}
	return reg
}

// ebx is the second register of the entry, which holds one below each count of bytes, partitions and ways.
func (e cpuIDCacheEntry) ebx() uint32 {
	return ((e.line - 1) & 0xfff) | (((e.partitions - 1) & 0x3ff) << 12) |
		(((e.ways - 1) & 0x3ff) << 22)
}

// ecx is the third register of the entry, which holds one below the count of sets.
func (e cpuIDCacheEntry) ecx() uint32 { return e.sets - 1 }

// cpuIDMockCPU is a machine that a test describes with the answers of its leaves. A leaf that the machine
// answers nothing for comes out with four zero registers. A CPU gives the same four zeros for a leaf that
// it lacks.
type cpuIDMockCPU struct {
	answers map[[2]uint32]cpuIDRegs
}

// set names the answer of one leaf and subleaf.
func (m *cpuIDMockCPU) set(leaf, sub uint32, regs cpuIDRegs) {
	if m.answers == nil {
		m.answers = make(map[[2]uint32]cpuIDRegs)
	}
	m.answers[[2]uint32{leaf, sub}] = regs
}

// vendor names the maker of the machine and the largest leaf that the machine answers. The first leaf
// reports the name as twelve bytes of text and the largest leaf as its first register.
func (m *cpuIDMockCPU) vendor(name string, maxLeaf uint32) {
	var text [12]byte
	copy(text[:], name)
	word := func(first int) uint32 {
		return uint32(text[first]) | uint32(text[first+1])<<8 | uint32(text[first+2])<<16 |
			uint32(text[first+3])<<24
	}
	m.set(cpuidLeafMax, 0, cpuIDRegs{
		eax: maxLeaf,
		ebx: word(0),
		ecx: word(8),
		edx: word(4),
	})
}

// caches writes the entries as the subleaves of a cache leaf. The first entry becomes subleaf zero, and
// the entries follow in the given order. The subleaf behind the last entry answers nothing. A CPU ends
// such a walk on that answer.
func (m *cpuIDMockCPU) caches(leaf uint32, entries ...cpuIDCacheEntry) {
	for sub, entry := range entries {
		m.set(leaf, uint32(sub), cpuIDRegs{eax: entry.eax(), ebx: entry.ebx(), ecx: entry.ecx()})
	}
}

// read is the machine as a reader of the leaves.
func (m *cpuIDMockCPU) read(leaf, sub uint32) (eax, ebx, ecx, edx uint32) {
	if regs, ok := m.answers[[2]uint32{leaf, sub}]; ok {
		return regs.eax, regs.ebx, regs.ecx, regs.edx
	}
	return 0, 0, 0, 0
}

// TestTopologyFromCPUIDLeaves guards that the four numbers of a machine come out of the leaves that its
// maker answers. A machine whose leaves are missing leaves its four numbers unknown. A walk of a cache
// leaf stops at the bound of cpuidCacheEntries subleaves, even when every subleaf answers an entry.
func TestTopologyFromCPUIDLeaves(t *testing.T) {
	// The entries describe the caches of a modern Intel CPU. Each cache sits on lines of 64 bytes and one
	// partition wide.
	//   - intelL1Data is the 8 way level one data cache of 48 KiB.
	//   - intelL1Inst is the 8 way level one instruction cache of 32 KiB.
	//   - intelL2 is the 8 way level two cache of 512 KiB.
	//   - intelL3 is the 16 way level three cache of 8 MiB.
	// intelUnified is a level one cache that holds both the instructions and the data of a core.
	var (
		intelL1Data = cpuIDCacheEntry{kind: cpuidCacheData, level: cpuidCacheLevel1, line: 64,
			partitions: 1, ways: 8, sets: 96}
		intelL1Inst  = cpuIDCacheEntry{kind: 2, level: cpuidCacheLevel1, line: 64, partitions: 1, ways: 8, sets: 64}
		intelL2      = cpuIDCacheEntry{kind: 3, level: cpuidCacheLevel2, line: 64, partitions: 1, ways: 8, sets: 1024}
		intelL3      = cpuIDCacheEntry{kind: 3, level: 3, line: 64, partitions: 1, ways: 16, sets: 8192}
		intelUnified = cpuIDCacheEntry{kind: 3, level: cpuidCacheLevel1, line: 64, partitions: 1, ways: 8, sets: 512}

		// amdL1Data, amdL1Inst, amdL2 and amdL3 name the same three levels for an AMD CPU. An AMD CPU
		// describes its caches in the extended topology cache leaf, and the AMD sizes differ from the
		// Intel sizes.
		amdL1Data = cpuIDCacheEntry{kind: cpuidCacheData, level: cpuidCacheLevel1, line: 64,
			partitions: 1, ways: 8, sets: 64}
		amdL1Inst = cpuIDCacheEntry{kind: 2, level: cpuidCacheLevel1, line: 64, partitions: 1, ways: 8,
			sets: 64}
		amdL2 = cpuIDCacheEntry{kind: 3, level: cpuidCacheLevel2, line: 64, partitions: 2, ways: 8, sets: 1024}
		amdL3 = cpuIDCacheEntry{kind: 3, level: 3, line: 64, partitions: 1, ways: 16, sets: 32768}
	)

	// amdFamily is the first register of leaf 1 of an AMD CPU of family 23. amdFamilyOld is the same
	// register of a CPU of family 21. amdThreads16 and intelThreads name the 16 hardware threads of a
	// package in the hints leaf. kibSize32 and kibSize512 are the two answers that the extended leaves
	// count in kibibytes. threadsMinusOne is the count of threads of a core that the extended core leaf
	// holds one below, so the value names two threads.
	const (
		amdFamily       = uint32(0x00800F81)
		amdFamilyOld    = uint32(0x00600FC3)
		amdThreads16    = uint32(16 << 16)
		intelThreads    = uint32(16 << 16)
		kibSize32       = uint32(32 << 24)
		kibSize512      = uint32(512 << 16)
		threadsMinusOne = uint32(1 << 8)
	)

	tests := []struct {
		name string
		cpu  func() *cpuIDMockCPU
		want cpuTopology
	}{
		{
			// An Intel CPU that answers every leaf the probe asks for.
			name: "intel with four caches and two threads per core",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("GenuineIntel", 0x1f)
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: 0x80030400, ebx: intelThreads, edx: cpuidBitHTT})
				m.caches(cpuidLeafCache, intelL1Data, intelL1Inst, intelL2, intelL3)
				m.set(cpuidLeafSMT, 0, cpuIDRegs{ebx: 2})
				m.set(cpuidLeafSMT, 1, cpuIDRegs{ebx: 16})
				return m
			},
			want: cpuTopology{l1Data: 49152, l2: 524288, threadsPerCore: 2, physicalCores: 8},
		},
		{
			// The same CPU with one thread on a core: the count of logical cores is the count of cores.
			name: "intel with one thread per core",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("GenuineIntel", 0x1f)
				m.set(cpuidLeafHints, 0, cpuIDRegs{ebx: intelThreads, edx: cpuidBitHTT})
				m.caches(cpuidLeafCache, intelL1Data, intelL1Inst, intelL2, intelL3)
				m.set(cpuidLeafSMT, 0, cpuIDRegs{ebx: 1})
				m.set(cpuidLeafSMT, 1, cpuIDRegs{ebx: 16})
				return m
			},
			want: cpuTopology{l1Data: 49152, l2: 524288, threadsPerCore: 1, physicalCores: 16},
		},
		{
			// A level one cache that holds both the instructions and the data of a core names no data size of
			// its own. The walk only moves the level one size on a data entry, so the size stays at the zero
			// of a level that no data entry described.
			name: "intel with a unified level one cache",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("GenuineIntel", 0x1f)
				m.set(cpuidLeafHints, 0, cpuIDRegs{ebx: intelThreads, edx: cpuidBitHTT})
				m.caches(cpuidLeafCache, intelUnified, intelL2)
				m.set(cpuidLeafSMT, 0, cpuIDRegs{ebx: 2})
				m.set(cpuidLeafSMT, 1, cpuIDRegs{ebx: 16})
				return m
			},
			want: cpuTopology{l1Data: 0, l2: 524288, threadsPerCore: 2, physicalCores: 8},
		},
		{
			// A cache leaf whose entries all name no kind describes no cache at all. The two sizes stay at
			// the zero of the two levels that no entry described.
			name: "intel whose cache leaf names nothing",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("GenuineIntel", 0x1f)
				m.set(cpuidLeafHints, 0, cpuIDRegs{ebx: intelThreads, edx: cpuidBitHTT})
				m.set(cpuidLeafSMT, 0, cpuIDRegs{ebx: 2})
				m.set(cpuidLeafSMT, 1, cpuIDRegs{ebx: 16})
				return m
			},
			want: cpuTopology{l1Data: 0, l2: 0, threadsPerCore: 2, physicalCores: 8},
		},
		{
			// A CPU that stops answering at leaf 3 has no cache leaf, so neither cache size is known. The
			// probe only reads a thread split at or above the cache leaf, so this CPU names one thread per
			// core. The cores of the package are then the 16 logical cores of the hints leaf.
			name: "intel below the cache leaf",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("GenuineIntel", 3)
				m.set(cpuidLeafHints, 0, cpuIDRegs{ebx: intelThreads, edx: cpuidBitHTT})
				return m
			},
			want: cpuTopology{l1Data: unknownCache, l2: unknownCache, threadsPerCore: 1, physicalCores: 16},
		},
		{
			// Between the cache leaf and the topology leaf, the threads of a core are the threads of the
			// package over the cores of the package.
			name: "intel below the topology leaf",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("GenuineIntel", 9)
				m.set(cpuidLeafHints, 0, cpuIDRegs{ebx: intelThreads, edx: cpuidBitHTT})
				m.caches(cpuidLeafCache, cpuIDCacheEntry{kind: cpuidCacheData, level: cpuidCacheLevel1,
					line: 64, partitions: 1, ways: 8, sets: 64, cores: 4})
				return m
			},
			want: cpuTopology{l1Data: 32768, l2: 0, threadsPerCore: 4, physicalCores: 4},
		},
		{
			// An Intel CPU that answers nothing at all: leaf 0 names no leaf above it, so no route is open.
			name: "intel with no leaves",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("GenuineIntel", 0)
				return m
			},
			want: cpuTopology{l1Data: unknownCache, l2: unknownCache, threadsPerCore: 1, physicalCores: 0},
		},
		{
			// The extended topology cache leaf of an AMD CPU of family 23 names the two cache sizes. The
			// threads of a core come from the extended core leaf.
			name: "amd with the topology cache leaf",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("AuthenticAMD", 0x1f)
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamily, ebx: amdThreads16, edx: cpuidBitHTT})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: 0x80000023})
				m.set(cpuidLeafExtHints, 0, cpuIDRegs{ecx: cpuidBitTOPEXT})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
				m.set(cpuidLeafAMDExt, 0, cpuIDRegs{ecx: kibSize512})
				m.caches(cpuidLeafAMDCache, amdL1Data, amdL1Inst, amdL2, amdL3)
				m.set(cpuidLeafAMDThread, 0, cpuIDRegs{ebx: threadsMinusOne})
				return m
			},
			want: cpuTopology{l1Data: 32768, l2: 1 << 20, threadsPerCore: 2, physicalCores: 8},
		},
		{
			// The same CPU without the extended topology cache leaf keeps the two sizes that the extended
			// instruction leaves named in kibibytes.
			name: "amd without the topology cache leaf",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("AuthenticAMD", 0x1f)
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamily, ebx: amdThreads16, edx: cpuidBitHTT})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: 0x8000001a})
				m.set(cpuidLeafExtHints, 0, cpuIDRegs{ecx: cpuidBitTOPEXT})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
				m.set(cpuidLeafAMDExt, 0, cpuIDRegs{ecx: kibSize512})
				m.set(cpuidLeafAMDThread, 0, cpuIDRegs{ebx: threadsMinusOne})
				return m
			},
			want: cpuTopology{l1Data: 32768, l2: 524288, threadsPerCore: 2, physicalCores: 8},
		},
		{
			// This CPU sets the topology bit, and the leaf behind the bit answers nothing. The walk of an
			// empty leaf describes no cache, so the sizes of the two extended leaves stay.
			name: "amd with the bit set and no leaf behind it",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("AuthenticAMD", 0x1f)
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamily, ebx: amdThreads16, edx: cpuidBitHTT})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: 0x8000001d})
				m.set(cpuidLeafExtHints, 0, cpuIDRegs{ecx: cpuidBitTOPEXT})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
				m.set(cpuidLeafAMDExt, 0, cpuIDRegs{ecx: kibSize512})
				m.set(cpuidLeafAMDThread, 0, cpuIDRegs{ebx: threadsMinusOne})
				return m
			},
			want: cpuTopology{l1Data: 32768, l2: 524288, threadsPerCore: 2, physicalCores: 8},
		},
		{
			// A CPU that stops at the leaf of the level one data cache leaves the level two size unknown.
			name: "amd with no leaf for the level two cache",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("AuthenticAMD", 0x1f)
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamily, ebx: amdThreads16, edx: cpuidBitHTT})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: cpuidLeafAMDInst})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
				return m
			},
			want: cpuTopology{l1Data: 32768, l2: unknownCache, threadsPerCore: 2, physicalCores: 8},
		},
		{
			// A CPU with no extended leaf at all reaches neither size.
			name: "amd with no extended leaves",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("AuthenticAMD", 0x1f)
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamily, ebx: amdThreads16, edx: cpuidBitHTT})
				return m
			},
			want: cpuTopology{l1Data: unknownCache, l2: unknownCache, threadsPerCore: 2, physicalCores: 8},
		},
		{
			// An AMD CPU of a family below family 23 does not reach the extended core leaf that names the
			// threads of a core. The CPU runs one thread per core, and the cores of the package are its
			// logical cores.
			name: "amd below the threaded families",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("AuthenticAMD", 0x1f)
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamilyOld, ebx: intelThreads, edx: cpuidBitHTT})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: 0x8000001a})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
				m.set(cpuidLeafAMDExt, 0, cpuIDRegs{ecx: kibSize512})
				return m
			},
			want: cpuTopology{l1Data: 32768, l2: 524288, threadsPerCore: 1, physicalCores: 16},
		},
		{
			// The same CPU with its hyperthreading bit clear runs one thread per core and counts every
			// logical core of the package as a core of its own.
			name: "amd without the hyperthreading bit",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("AuthenticAMD", 0x1f)
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamily, ebx: amdThreads16})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: 0x8000001a})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
				m.set(cpuidLeafAMDExt, 0, cpuIDRegs{ecx: kibSize512})
				return m
			},
			want: cpuTopology{l1Data: 32768, l2: 524288, threadsPerCore: 1, physicalCores: 16},
		},
		{
			// The hints leaf of this CPU names no threads for its package, so the count of logical cores
			// comes to nothing. The probe then reads the cores of the package from the extended core leaf,
			// which holds one below the count.
			name: "amd with no thread count in the hints leaf",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("AuthenticAMD", 0x1f)
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamily, edx: cpuidBitHTT})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: 0x8000001a})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
				m.set(cpuidLeafAMDExt, 0, cpuIDRegs{ecx: kibSize512})
				m.set(cpuidLeafAMDCore, 0, cpuIDRegs{ecx: 7})
				m.set(cpuidLeafAMDThread, 0, cpuIDRegs{ebx: threadsMinusOne})
				return m
			},
			want: cpuTopology{l1Data: 32768, l2: 524288, threadsPerCore: 2, physicalCores: 8},
		},
		{
			// A Hygon CPU takes the AMD route for its two cache sizes. The probe only reads the thread leaves
			// of an AMD CPU for an AMD CPU, so this Hygon CPU runs one thread per core.
			name: "hygon with amd caches",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("HygonGenuine", 0x1f)
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamily, ebx: amdThreads16, edx: cpuidBitHTT})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: 0x8000001a})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
				m.set(cpuidLeafAMDExt, 0, cpuIDRegs{ecx: kibSize512})
				return m
			},
			want: cpuTopology{l1Data: 32768, l2: 524288, threadsPerCore: 1, physicalCores: 16},
		},
		{
			// A maker whose leaves the probe does not read answers no size and no core.
			name: "a maker the probe does not read",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("VIA VIA VIA ", 0x1f)
				m.set(cpuidLeafHints, 0, cpuIDRegs{ebx: amdThreads16, edx: cpuidBitHTT})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: 0x8000001a})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
				m.set(cpuidLeafAMDExt, 0, cpuIDRegs{ecx: kibSize512})
				m.caches(cpuidLeafCache, intelL1Data, intelL2)
				return m
			},
			want: cpuTopology{l1Data: unknownCache, l2: unknownCache, threadsPerCore: 1, physicalCores: 0},
		},
		{
			// A hypervisor can answer every subleaf of the cache leaf, even past the caches the machine has.
			// The walk covers cpuidCacheEntries subleaves at most, so the walk stops at that bound. The two
			// sizes of the entries that the walk did read stay.
			name: "a cache leaf that never ends",
			cpu: func() *cpuIDMockCPU {
				m := &cpuIDMockCPU{}
				m.vendor("GenuineIntel", 0x1f)
				m.set(cpuidLeafHints, 0, cpuIDRegs{ebx: intelThreads, edx: cpuidBitHTT})
				m.set(cpuidLeafSMT, 0, cpuIDRegs{ebx: 2})
				m.set(cpuidLeafSMT, 1, cpuIDRegs{ebx: 16})
				for sub := uint32(0); sub < cpuidCacheEntries+8; sub++ {
					entry := intelL1Data
					if sub%2 == 1 {
						entry = intelL2
					}
					m.set(cpuidLeafCache, sub, cpuIDRegs{eax: entry.eax(), ebx: entry.ebx(),
						ecx: entry.ecx()})
				}
				return m
			},
			want: cpuTopology{l1Data: 49152, l2: 524288, threadsPerCore: 2, physicalCores: 8},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			cpu := test.cpu()
			if got := topologyFromCPUID(cpu.read); got != test.want {
				t.Errorf("topologyFromCPUID() = %+v, want %+v", got, test.want)
			}
		})
	}
}
