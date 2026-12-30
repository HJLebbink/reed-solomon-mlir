//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

import (
	"fmt"
	"strings"
	"testing"
)

// This file tests the dispatch of the generated GF(2^8) matrix kernels of amd64 that belong to one
// architecture. galois_gf256_dispatch_test.go holds the tests of both architectures. The kernels of the
// amd64 tables read the coefficient argument in two forms.

// gf256NibbleTargets names the two targets of the nibble family of amd64. The kernels of the AVX2
// target look up a nibble across the 32 bytes of a YMM register. The kernels of the AVX-512 target
// without GFNI look one up across the 64 bytes of a ZMM register.
func gf256NibbleTargets() []gf256NibbleTarget {
	return []gf256NibbleTarget{
		{prefix: "mulAvx2", width: gf256Avx2Vector},
		{prefix: "mulAvx512BW", width: gf256Avx512BWVector},
	}
}

// TestGf256Avx512BWRowsNameTheirMaskedKernel checks that every row of the avx512bw table names a
// masked kernel, and that this kernel has the target, the shape and the coefficient family of its
// row. The 87382-byte shard of a 1 MiB block of 12 inputs leaves a tail on every row of 12 inputs. A
// row without a masked kernel sends those bytes to the portable kernel. The test reads kernel names,
// so it also checks the table on a CPU that cannot run it.
func TestGf256Avx512BWRowsNameTheirMaskedKernel(t *testing.T) {
	const target = "mulAvx512BW_"
	rows := 0
	for i := range gf256Dispatches {
		d := &gf256Dispatches[i]
		if d.name != "avx512bw" {
			continue
		}
		for j := range d.rows {
			r := &d.rows[j]
			rows++
			if r.tail == nil {
				t.Errorf("row %s of the %s table names no masked kernel, so the bytes its call leaves below its last whole iteration go to the portable kernel",
					r.name, d.name)
				continue
			}
			name := gf256KernelFuncName(r.tail)
			family := "table"
			if r.cbit {
				family = "coefficient-bit"
			}
			if head := fmt.Sprintf("%s%dx%d_", target, r.inputs, r.outputs); !strings.HasPrefix(name, head) {
				t.Errorf("the masked kernel %s of the %s row %s of the %s table is not a kernel of %s of %dx%d",
					name, family, r.name, d.name, target, r.inputs, r.outputs)
			}
			if !strings.Contains(name, "_tail") {
				t.Errorf("the name %s of the masked kernel of the %s row %s says a kernel that is not masked",
					name, family, r.name)
			}
			if strings.Contains(name, "cbit") != r.cbit {
				t.Errorf("the masked kernel %s of the %s row %s is of another coefficient family than its row",
					name, family, r.name)
			}
		}
	}
	if rows == 0 {
		t.Errorf("no dispatch table of this architecture is named avx512bw, so the check of the masked kernels of its rows guards nothing")
	}
}
