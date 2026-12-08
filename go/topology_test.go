package reedsolomon

import (
	"runtime"
	"testing"
)

// The four numbers of the machine that [reedSolomon.tune] cuts the bytes of a coding call with, which the
// probe of the build answers once for the program. The test below logs them, so a run of the package can
// be set beside the numbers that the upstream package of Klaus Post reads on the same machine.

const (
	// probeCacheFloor and probeCacheCeiling are the two bounds that the bytes of one cache of a core sit
	// inside. No core of a machine that runs this package owns a smaller cache, and no cache of one core
	// reaches past the size where the tuning of a call stops cutting a block at all.
	probeCacheFloor   = 512
	probeCacheCeiling = 256 << 20

	// probeThreadCeiling is the count of hardware threads that one core shares on any machine that runs
	// this package, and probeCoreCeiling is the count of cores that such a machine holds.
	probeThreadCeiling = 16
	probeCoreCeiling   = 4096
)

// TestTopologyProbeAnswers guards that the probe of this machine answers a count of threads, a count of
// cores, and two cache sizes that the tuning of a coding call can work with, where a size it cannot reach
// stays unknown, and logs the four answers beside the counts of the machine itself.
func TestTopologyProbeAnswers(t *testing.T) {
	t.Logf("topology l1Data=%d l2=%d threadsPerCore=%d physicalCores=%d", topology.l1Data, topology.l2,
		topology.threadsPerCore, topology.physicalCores)
	t.Logf("machine GOOS=%s GOARCH=%s NumCPU=%d GOMAXPROCS=%d", runtime.GOOS, runtime.GOARCH,
		runtime.NumCPU(), runtime.GOMAXPROCS(0))
	for _, size := range []struct {
		name string
		got  int
	}{{"l1Data", topology.l1Data}, {"l2", topology.l2}} {
		if size.got == unknownCache || size.got == 0 {
			continue
		}
		if size.got < probeCacheFloor || size.got > probeCacheCeiling || size.got%cacheLine != 0 {
			t.Errorf("topology.%s = %d, want a whole count of cache lines between %d and %d bytes",
				size.name, size.got, probeCacheFloor, probeCacheCeiling)
		}
	}
	if topology.threadsPerCore < 1 || topology.threadsPerCore > probeThreadCeiling {
		t.Errorf("topology.threadsPerCore = %d, want between 1 and %d", topology.threadsPerCore,
			probeThreadCeiling)
	}
	if topology.physicalCores < 1 || topology.physicalCores > probeCoreCeiling {
		t.Errorf("topology.physicalCores = %d, want between 1 and %d", topology.physicalCores,
			probeCoreCeiling)
	}
}
