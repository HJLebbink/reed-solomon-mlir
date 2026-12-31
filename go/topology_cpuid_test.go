package reedsolomon

import (
	"encoding/binary"
	"testing"
)

// These tests describe a CPU by its answers to CPUID, so that every kind of CPU can be tested on any machine.

type cpuIDRegs struct {
	eax, ebx, ecx, edx uint32
}

// cpuIDCacheEntry describes one cache as the leaves for caches do. cores is the count of cores of the package, which
// Intel puts into the first entry.
type cpuIDCacheEntry struct {
	kind, level uint32
	line        uint32
	partitions  uint32
	ways        uint32
	sets        uint32
	cores       uint32
}

// eax packs the kind into bits 0 to 3, the level into bits 5 to 7 and the cores, less one, into bits 26 to 31.
func (e cpuIDCacheEntry) eax() uint32 {
	reg := e.kind | ((e.level & 7) << 5)
	if e.cores > 0 {
		reg |= ((e.cores - 1) & 0x3f) << 26
	}
	return reg
}

// ebx packs the line size, the partitions and the ways, each less one.
func (e cpuIDCacheEntry) ebx() uint32 {
	return ((e.line - 1) & 0xfff) | (((e.partitions - 1) & 0x3ff) << 12) |
		(((e.ways - 1) & 0x3ff) << 22)
}

func (e cpuIDCacheEntry) ecx() uint32 { return e.sets - 1 }

// cpuIDMockCPU answers a leaf that it does not know with zeros, as a CPU does.
type cpuIDMockCPU struct {
	answers map[[2]uint32]cpuIDRegs
}

func (m *cpuIDMockCPU) set(leaf, sub uint32, regs cpuIDRegs) {
	m.answers[[2]uint32{leaf, sub}] = regs
}

// vendor sets leaf 0. It has the name of the maker in EBX, EDX and ECX, in that order.
func (m *cpuIDMockCPU) vendor(name string, maxLeaf uint32) {
	var text [12]byte
	copy(text[:], name)
	word := func(first int) uint32 { return binary.LittleEndian.Uint32(text[first:]) }
	m.set(cpuidLeafMax, 0, cpuIDRegs{
		eax: maxLeaf,
		ebx: word(0),
		ecx: word(8),
		edx: word(4),
	})
}

// caches gives each cache a subleaf. The subleaf behind the last one stays 0, which ends the list.
func (m *cpuIDMockCPU) caches(leaf uint32, entries ...cpuIDCacheEntry) {
	for sub, entry := range entries {
		m.set(leaf, uint32(sub), cpuIDRegs{eax: entry.eax(), ebx: entry.ebx(), ecx: entry.ecx()})
	}
}

func (m *cpuIDMockCPU) read(leaf, sub uint32) (eax, ebx, ecx, edx uint32) {
	regs := m.answers[[2]uint32{leaf, sub}]
	return regs.eax, regs.ebx, regs.ecx, regs.edx
}

func TestTopologyFromCPUIDLeaves(t *testing.T) {
	// The first level caches have 48 KiB for data and 32 KiB for instructions. The others have 512 KiB and 8 MiB.
	// intelUnified holds data and instructions, so it does not count as a data cache.
	var (
		intelL1Data = cpuIDCacheEntry{kind: cpuidCacheData, level: cpuidCacheLevel1, line: 64,
			partitions: 1, ways: 8, sets: 96}
		intelL1Inst  = cpuIDCacheEntry{kind: 2, level: cpuidCacheLevel1, line: 64, partitions: 1, ways: 8, sets: 64}
		intelL2      = cpuIDCacheEntry{kind: 3, level: cpuidCacheLevel2, line: 64, partitions: 1, ways: 8, sets: 1024}
		intelL3      = cpuIDCacheEntry{kind: 3, level: 3, line: 64, partitions: 1, ways: 16, sets: 8192}
		intelUnified = cpuIDCacheEntry{kind: 3, level: cpuidCacheLevel1, line: 64, partitions: 1, ways: 8, sets: 512}

		// The first level caches have 32 KiB each. The others have 1 MiB and 32 MiB.
		amdL1Data = cpuIDCacheEntry{kind: cpuidCacheData, level: cpuidCacheLevel1, line: 64,
			partitions: 1, ways: 8, sets: 64}
		amdL1Inst = cpuIDCacheEntry{kind: 2, level: cpuidCacheLevel1, line: 64, partitions: 1, ways: 8,
			sets: 64}
		amdL2 = cpuIDCacheEntry{kind: 3, level: cpuidCacheLevel2, line: 64, partitions: 2, ways: 8, sets: 1024}
		amdL3 = cpuIDCacheEntry{kind: 3, level: 3, line: 64, partitions: 1, ways: 16, sets: 32768}
	)

	// The families 23 and 21 of AMD, 16 threads per package, caches of 32 KiB and 512 KiB, and two threads per core,
	// stored as one less.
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
		name    string
		maker   string
		maxLeaf uint32
		leaves  func(m *cpuIDMockCPU)
		want    cpuTopology
	}{
		{
			name:  "intel with four caches and two threads per core",
			maker: "GenuineIntel", maxLeaf: 0x1f,
			leaves: func(m *cpuIDMockCPU) {
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: 0x80030400, ebx: intelThreads, edx: cpuidBitHTT})
				m.caches(cpuidLeafCache, intelL1Data, intelL1Inst, intelL2, intelL3)
				m.set(cpuidLeafSMT, 0, cpuIDRegs{ebx: 2})
				m.set(cpuidLeafSMT, 1, cpuIDRegs{ebx: 16})
			},
			want: cpuTopology{l1Data: 49152, l2: 524288, threadsPerCore: 2, physicalCores: 8},
		},
		{
			name:  "intel with one thread per core",
			maker: "GenuineIntel", maxLeaf: 0x1f,
			leaves: func(m *cpuIDMockCPU) {
				m.set(cpuidLeafHints, 0, cpuIDRegs{ebx: intelThreads, edx: cpuidBitHTT})
				m.caches(cpuidLeafCache, intelL1Data, intelL1Inst, intelL2, intelL3)
				m.set(cpuidLeafSMT, 0, cpuIDRegs{ebx: 1})
				m.set(cpuidLeafSMT, 1, cpuIDRegs{ebx: 16})
			},
			want: cpuTopology{l1Data: 49152, l2: 524288, threadsPerCore: 1, physicalCores: 16},
		},
		{
			// Only a data cache sets the first level size.
			name:  "intel with a unified level one cache",
			maker: "GenuineIntel", maxLeaf: 0x1f,
			leaves: func(m *cpuIDMockCPU) {
				m.set(cpuidLeafHints, 0, cpuIDRegs{ebx: intelThreads, edx: cpuidBitHTT})
				m.caches(cpuidLeafCache, intelUnified, intelL2)
				m.set(cpuidLeafSMT, 0, cpuIDRegs{ebx: 2})
				m.set(cpuidLeafSMT, 1, cpuIDRegs{ebx: 16})
			},
			want: cpuTopology{l1Data: 0, l2: 524288, threadsPerCore: 2, physicalCores: 8},
		},
		{
			name:  "intel whose cache leaf names nothing",
			maker: "GenuineIntel", maxLeaf: 0x1f,
			leaves: func(m *cpuIDMockCPU) {
				m.set(cpuidLeafHints, 0, cpuIDRegs{ebx: intelThreads, edx: cpuidBitHTT})
				m.set(cpuidLeafSMT, 0, cpuIDRegs{ebx: 2})
				m.set(cpuidLeafSMT, 1, cpuIDRegs{ebx: 16})
			},
			want: cpuTopology{l1Data: 0, l2: 0, threadsPerCore: 2, physicalCores: 8},
		},
		{
			// Without the leaf for caches, nothing says how many threads a core has, so it counts as one.
			name:  "intel below the cache leaf",
			maker: "GenuineIntel", maxLeaf: 3,
			leaves: func(m *cpuIDMockCPU) {
				m.set(cpuidLeafHints, 0, cpuIDRegs{ebx: intelThreads, edx: cpuidBitHTT})
			},
			want: cpuTopology{l1Data: unknownCache, l2: unknownCache, threadsPerCore: 1, physicalCores: 16},
		},
		{
			// The package has 16 threads and 4 cores.
			name:  "intel below the topology leaf",
			maker: "GenuineIntel", maxLeaf: 9,
			leaves: func(m *cpuIDMockCPU) {
				m.set(cpuidLeafHints, 0, cpuIDRegs{ebx: intelThreads, edx: cpuidBitHTT})
				m.caches(cpuidLeafCache, cpuIDCacheEntry{kind: cpuidCacheData, level: cpuidCacheLevel1,
					line: 64, partitions: 1, ways: 8, sets: 64, cores: 4})
			},
			want: cpuTopology{l1Data: 32768, l2: 0, threadsPerCore: 4, physicalCores: 4},
		},
		{
			name:  "intel with no leaves",
			maker: "GenuineIntel", maxLeaf: 0,
			leaves: func(m *cpuIDMockCPU) {
			},
			want: cpuTopology{l1Data: unknownCache, l2: unknownCache, threadsPerCore: 1, physicalCores: 0},
		},
		{
			name:  "amd with the topology cache leaf",
			maker: "AuthenticAMD", maxLeaf: 0x1f,
			leaves: func(m *cpuIDMockCPU) {
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamily, ebx: amdThreads16, edx: cpuidBitHTT})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: 0x80000023})
				m.set(cpuidLeafExtHints, 0, cpuIDRegs{ecx: cpuidBitTOPEXT})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
				m.set(cpuidLeafAMDExt, 0, cpuIDRegs{ecx: kibSize512})
				m.caches(cpuidLeafAMDCache, amdL1Data, amdL1Inst, amdL2, amdL3)
				m.set(cpuidLeafAMDThread, 0, cpuIDRegs{ebx: threadsMinusOne})
			},
			want: cpuTopology{l1Data: 32768, l2: 1 << 20, threadsPerCore: 2, physicalCores: 8},
		},
		{
			// The sizes come from the older leaves.
			name:  "amd without the topology cache leaf",
			maker: "AuthenticAMD", maxLeaf: 0x1f,
			leaves: func(m *cpuIDMockCPU) {
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamily, ebx: amdThreads16, edx: cpuidBitHTT})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: 0x8000001a})
				m.set(cpuidLeafExtHints, 0, cpuIDRegs{ecx: cpuidBitTOPEXT})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
				m.set(cpuidLeafAMDExt, 0, cpuIDRegs{ecx: kibSize512})
				m.set(cpuidLeafAMDThread, 0, cpuIDRegs{ebx: threadsMinusOne})
			},
			want: cpuTopology{l1Data: 32768, l2: 524288, threadsPerCore: 2, physicalCores: 8},
		},
		{
			// The sizes come from the older leaves too.
			name:  "amd with the bit set and no leaf behind it",
			maker: "AuthenticAMD", maxLeaf: 0x1f,
			leaves: func(m *cpuIDMockCPU) {
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamily, ebx: amdThreads16, edx: cpuidBitHTT})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: 0x8000001d})
				m.set(cpuidLeafExtHints, 0, cpuIDRegs{ecx: cpuidBitTOPEXT})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
				m.set(cpuidLeafAMDExt, 0, cpuIDRegs{ecx: kibSize512})
				m.set(cpuidLeafAMDThread, 0, cpuIDRegs{ebx: threadsMinusOne})
			},
			want: cpuTopology{l1Data: 32768, l2: 524288, threadsPerCore: 2, physicalCores: 8},
		},
		{
			name:  "amd with no leaf for the level two cache",
			maker: "AuthenticAMD", maxLeaf: 0x1f,
			leaves: func(m *cpuIDMockCPU) {
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamily, ebx: amdThreads16, edx: cpuidBitHTT})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: cpuidLeafAMDInst})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
			},
			want: cpuTopology{l1Data: 32768, l2: unknownCache, threadsPerCore: 2, physicalCores: 8},
		},
		{
			name:  "amd with no extended leaves",
			maker: "AuthenticAMD", maxLeaf: 0x1f,
			leaves: func(m *cpuIDMockCPU) {
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamily, ebx: amdThreads16, edx: cpuidBitHTT})
			},
			want: cpuTopology{l1Data: unknownCache, l2: unknownCache, threadsPerCore: 2, physicalCores: 8},
		},
		{
			// Families before 23 have one thread per core.
			name:  "amd below the threaded families",
			maker: "AuthenticAMD", maxLeaf: 0x1f,
			leaves: func(m *cpuIDMockCPU) {
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamilyOld, ebx: intelThreads, edx: cpuidBitHTT})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: 0x8000001a})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
				m.set(cpuidLeafAMDExt, 0, cpuIDRegs{ecx: kibSize512})
			},
			want: cpuTopology{l1Data: 32768, l2: 524288, threadsPerCore: 1, physicalCores: 16},
		},
		{
			name:  "amd without the hyperthreading bit",
			maker: "AuthenticAMD", maxLeaf: 0x1f,
			leaves: func(m *cpuIDMockCPU) {
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamily, ebx: amdThreads16})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: 0x8000001a})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
				m.set(cpuidLeafAMDExt, 0, cpuIDRegs{ecx: kibSize512})
			},
			want: cpuTopology{l1Data: 32768, l2: 524288, threadsPerCore: 1, physicalCores: 16},
		},
		{
			// The count of cores comes from another leaf, which stores one less.
			name:  "amd with no thread count in the hints leaf",
			maker: "AuthenticAMD", maxLeaf: 0x1f,
			leaves: func(m *cpuIDMockCPU) {
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamily, edx: cpuidBitHTT})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: 0x8000001a})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
				m.set(cpuidLeafAMDExt, 0, cpuIDRegs{ecx: kibSize512})
				m.set(cpuidLeafAMDCore, 0, cpuIDRegs{ecx: 7})
				m.set(cpuidLeafAMDThread, 0, cpuIDRegs{ebx: threadsMinusOne})
			},
			want: cpuTopology{l1Data: 32768, l2: 524288, threadsPerCore: 2, physicalCores: 8},
		},
		{
			// Upstream reads the threads only on a CPU that names itself AMD.
			name:  "hygon with amd caches",
			maker: "HygonGenuine", maxLeaf: 0x1f,
			leaves: func(m *cpuIDMockCPU) {
				m.set(cpuidLeafHints, 0, cpuIDRegs{eax: amdFamily, ebx: amdThreads16, edx: cpuidBitHTT})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: 0x8000001a})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
				m.set(cpuidLeafAMDExt, 0, cpuIDRegs{ecx: kibSize512})
			},
			want: cpuTopology{l1Data: 32768, l2: 524288, threadsPerCore: 1, physicalCores: 16},
		},
		{
			name:  "a maker the probe does not read",
			maker: "VIA VIA VIA ", maxLeaf: 0x1f,
			leaves: func(m *cpuIDMockCPU) {
				m.set(cpuidLeafHints, 0, cpuIDRegs{ebx: amdThreads16, edx: cpuidBitHTT})
				m.set(cpuidLeafExtMax, 0, cpuIDRegs{eax: 0x8000001a})
				m.set(cpuidLeafAMDInst, 0, cpuIDRegs{ecx: kibSize32})
				m.set(cpuidLeafAMDExt, 0, cpuIDRegs{ecx: kibSize512})
				m.caches(cpuidLeafCache, intelL1Data, intelL2)
			},
			want: cpuTopology{l1Data: unknownCache, l2: unknownCache, threadsPerCore: 1, physicalCores: 0},
		},
		{
			// Some hypervisors answer every subleaf with the same cache.
			name:  "a cache leaf that never ends",
			maker: "GenuineIntel", maxLeaf: 0x1f,
			leaves: func(m *cpuIDMockCPU) {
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
			},
			want: cpuTopology{l1Data: 49152, l2: 524288, threadsPerCore: 2, physicalCores: 8},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			cpu := &cpuIDMockCPU{answers: map[[2]uint32]cpuIDRegs{}}
			cpu.vendor(test.maker, test.maxLeaf)
			test.leaves(cpu)
			if got := topologyFromCPUID(cpu.read); got != test.want {
				t.Errorf("topologyFromCPUID() = %+v, want %+v", got, test.want)
			}
		})
	}
}
