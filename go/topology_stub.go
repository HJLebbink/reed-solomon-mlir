//go:build (!(amd64 || 386) || appengine || noasm || nogen || nopshufb || !gc) && !(darwin && arm64)

package reedsolomon

import "runtime"

// The stand-in for the probe of the caches and the cores, for every target whose program cannot run the
// CPUID instruction that [topology_x86.go] reads its numbers from. Each answer below is the answer that
// upstream gives on the same target, and the doc comment names the one place where a stand-in is needed.
//
// The upstream probe asks the CPUID instruction, which is an x86 instruction. On ARM64 it runs a probe
// of the operating system instead, and on every other architecture it runs no probe at all.
//
// Every answer below keeps the answer of the upstream probe on the same target, and the ranges a coding
// call cuts follow those answers. The one place where the two packages part is a codec built with
// [WithAutoGoroutines]. [autoBlockFloor] caps the count of goroutines of such a codec below the count
// these answers give it. Such a codec therefore cuts a block into fewer and longer ranges than upstream
// does.
//
// On Linux and every other system on ARM64, except macOS on ARM64, the upstream probe answers both
// cache sizes unknown and one hardware thread per core. The probe also answers as many cores as the
// program has logical cores. Those are the answers below, so a coding call whose caller named no
// shard size cuts a block into the same ranges in the two packages on such a machine. macOS on
// ARM64 reads its sizes from the kernel instead, which [topology_darwin_arm64.go] does too.
//
// Every other architecture holds riscv64, ppc64le, s390x and arm. The upstream probe runs no route
// of its own there. The probe answers both cache sizes unknown and one hardware thread per core,
// which are the answers below. The count of physical cores of the probe stays at the zero of a
// number the probe never reached. The stand-in names the logical cores of the program instead,
// which is the count of cores a reader of the field can work with. The one call that reads the
// count compares it with a count of goroutines, and only where a core has more than one hardware
// thread. The two packages therefore take the same branch on every shape. The byte ranges of a
// block whose caller named no shard size are the same either way.
//
// Under the noasm setting and under gccgo the package carries no assembly. The upstream package
// then turns its whole probe off as well and answers its unknown numbers on x86 too. On such a
// build the sizes and the threads of a core are the same answers as the ones below. Only the count
// of cores of upstream stays at zero, and no coding call reads that count while one thread runs on
// a core.

// probeTopology answers the two cache sizes unknown, one hardware thread per core, and one core per
// logical core of the program.
func probeTopology() cpuTopology {
	return cpuTopology{
		l1Data:         unknownCache,
		l2:             unknownCache,
		threadsPerCore: 1,
		physicalCores:  runtime.NumCPU(),
	}
}
