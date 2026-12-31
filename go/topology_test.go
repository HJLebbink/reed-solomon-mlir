package reedsolomon

import (
	"runtime"
	"testing"
)

// TestTopologyProbeAnswers checks that the probe of this machine answers numbers that the tuning of a call can work with.
func TestTopologyProbeAnswers(t *testing.T) {
	t.Logf("%+v on %s/%s with %d logical cores", topology, runtime.GOOS, runtime.GOARCH, runtime.NumCPU())
	for _, size := range []int{topology.l1Data, topology.l2} {
		if size != unknownCache && (size < 512 || size > 256<<20 || size%cacheLine != 0) {
			t.Errorf("a cache of %d bytes", size)
		}
	}
	if topology.threadsPerCore < 1 || topology.threadsPerCore > 16 || topology.physicalCores < 1 {
		t.Errorf("%d cores of %d threads", topology.physicalCores, topology.threadsPerCore)
	}
}
