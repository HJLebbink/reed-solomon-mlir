package reedsolomon

import "testing"

// The reading of the CPUID leaves is checked here against machines whose answers the test wrote out, so
// the four numbers of an Intel CPU and of an AMD CPU are checked on any machine and not only on one that
// runs x86 code. Each case names the leaves its CPU answers and the four numbers those leaves add up to.

// cpuIDRegs is the four registers that one leaf and subleaf answer with.
type cpuIDRegs struct {
	eax, ebx, ecx, edx uint32
}

// cpuIDCacheEntry is one entry of a cache leaf: the kind of cache it describes and the level it sits at,
// and how the bytes of the cache are spread over lines of a whole count of bytes, over partitions, over
// ways of associativity, and over sets. cores is the count of cores of the package that the entry names
// beside its cache, which only the first entry of an Intel cache leaf does.
type cpuIDCacheEntry struct {
	kind, level uint32
	line        uint32
	partitions  uint32
	ways        uint32
	sets        uint32
	cores       uint32
}

// eax is the first register of the entry, which holds the kind in its low bits, the level above them,
// and the count of cores of the package in its top bits.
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

// cpuIDMockCPU is a machine that a test describes with the answers of its leaves. A leaf the machine
// answers nothing for comes out with four zero registers, which is what a CPU gives for a leaf it lacks.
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

// vendor names the maker of the machine and the largest leaf it answers, which the first leaf reports
// together as twelve bytes of text and a count.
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

// caches writes the entries as the subleaves of a cache leaf, in the order given, where subleaf zero
// comes first. The subleaf behind the last entry answers nothing, which is how a CPU ends such a walk.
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
// maker answers them from, that a machine whose leaves are missing leaves its numbers unknown, and that a
// walk of a cache leaf ends however many entries it is handed.
func TestTopologyFromCPUIDLeaves(t *testing.T) {
	// intelCache is the cache description of a modern Intel CPU: a level one data cache of 48 KiB, a
	// level one instruction cache of 32 KiB, a level two cache of 512 KiB, and a level three cache of
	// 8 MiB, all on lines of 64 bytes, one partition wide, and 8 ways deep.
	var (
		intelL1Data = cpuIDCacheEntry{kind: cpuidCacheData, level: cpuidCacheLevel1, line: 64,
			partitions: 1, ways: 8, sets: 96}
		intelL1Inst  = cpuIDCacheEntry{kind: 2, level: cpuidCacheLevel1, line: 64, partitions: 1, ways: 8, sets: 64}
		intelL2      = cpuIDCacheEntry{kind: 3, level: cpuidCacheLevel2, line: 64, partitions: 1, ways: 8, sets: 1024}
		intelL3      = cpuIDCacheEntry{kind: 3, level: 3, line: 64, partitions: 1, ways: 16, sets: 8192}
		intelUnified = cpuIDCacheEntry{kind: 3, level: cpuidCacheLevel1, line: 64, partitions: 1, ways: 8, sets: 512}

		// amdL1Data, amdL1Inst, amdL2 and amdL3 are the same three levels as an AMD CPU describes them in
		// its extended topology cache leaf.
		amdL1Data = cpuIDCacheEntry{kind: cpuidCacheData, level: cpuidCacheLevel1, line: 64,
			partitions: 1, ways: 8, sets: 64}
		amdL1Inst = cpuIDCacheEntry{kind: 2, level: cpuidCacheLevel1, line: 64, partitions: 1, ways: 8,
			sets: 64}
		amdL2 = cpuIDCacheEntry{kind: 3, level: cpuidCacheLevel2, line: 64, partitions: 2, ways: 8, sets: 1024}
		amdL3 = cpuIDCacheEntry{kind: 3, level: 3, line: 64, partitions: 1, ways: 16, sets: 32768}
	)

	// amdFamily is the first register of leaf 1 of an AMD CPU of family 23, and amdFamilyOld the same
	// register of a CPU of family 21. amdThreads16 and intelThreads name the 16 hardware threads of a
	// package in the hints leaf, kibSize32 and kibSize512 the two sizes that the extended leaves count in
	// kibibytes, and threadsMinusOne the count of threads of a core that the extended core leaf holds one
	// below, which is two threads.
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
			// A level one cache that holds the instructions and the data of a core names no data size of
			// its own, so the data size stays at the zero of a level no entry named a size for.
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
			// A cache leaf that names no kind of cache describes no cache, which leaves both sizes at the
			// zero of a level no entry named a size for.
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
			// A CPU that stops answering at leaf 3 has no cache leaf at all, and no topology leaf either,
			// so its threads come from the hints leaf over the cores its first cache entry names.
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
			// An AMD CPU of the families that answer the extended topology cache leaf: the entries of that
			// leaf say the sizes, and the threads of a core come from the extended core leaf.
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
			// A CPU with the bit for the topology leaf set but no leaf behind it keeps the same two sizes,
			// because the walk of a leaf that answers nothing describes nothing.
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
			// A CPU of a family below the ones that name the threads of a core in the extended leaves runs
			// one thread per core, because its topology leaf answers nothing and it has no other answer.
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
			// A CPU that names no threads of its package in the hints leaf reaches the count of cores of
			// the extended core leaf, which names one below the count it holds.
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
			// A Hygon CPU takes the AMD route for its caches and the plain answer for its threads, because
			// the thread leaves of an AMD CPU are not read for its maker.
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
			// A hypervisor that answers every subleaf of the cache leaf, even past the caches the machine
			// has, keeps the walk inside its bound, and the bound is the count of subleaves it names.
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
