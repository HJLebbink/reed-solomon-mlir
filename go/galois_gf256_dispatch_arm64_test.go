//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

import "testing"

// This file tests the dispatch of the generated GF(2^8) matrix kernels of arm64 that belong to one
// architecture. The shared tests of galois_gf256_dispatch_test.go walk the list of tables this file
// names. The file reports what the CPU detection found, and it holds the relation between the two
// tables. The NEON kernels read the coefficient argument in one form.

// gf256TestTables names the two dispatch tables of arm64 and the value that pins New to each, in the
// order of preference the dispatch tries them in.
func gf256TestTables() []gf256TestTable {
	tables := make([]gf256TestTable, len(gf256Dispatches))
	for i := range gf256Dispatches {
		tables[i] = gf256TestTable{d: &gf256Dispatches[i], pin: gf256PinNeon + i}
	}
	return tables
}

// gf256NibbleTargets names the two tables of the nibble family of arm64, which differ by the ternary XOR
// of the SHA3 extension and are built at one vector length.
func gf256NibbleTargets() []gf256NibbleTarget {
	return []gf256NibbleTarget{
		{prefix: "mulNeon", width: gf256NeonVector},
		{prefix: "mulNeonNoSHA3", width: gf256NeonVector},
	}
}

// TestGf256ReportsTheDetectedFeatures logs the feature the arm64 detection reads and the table that
// choice gives the encoders of this program. The invariant of the test is that a table always serves.
// The table without SHA3 needs no feature beyond the Advanced SIMD that every arm64 CPU that Go runs
// on has. A run that reports no table has therefore lost that table out of the list.
func TestGf256ReportsTheDetectedFeatures(t *testing.T) {
	for i := range gf256Dispatches {
		d := &gf256Dispatches[i]
		t.Logf("%s: %d rows, the CPU can run them: %t", d.name, len(d.rows), d.ready())
	}
	d := gf256Chosen(0)
	if d == nil {
		t.Fatalf("no dispatch table of arm64 serves this CPU, so no generated kernel runs here")
	}
	t.Logf("the CPU reports SHA3: %t; the encoders of this program run the %s table", cpuSHA3, d.name)
}

// TestGf256NoSHA3TableMirrorsTheSHA3Table compares the two tables row by row. The invariant of the
// test is that a CPU without the SHA3 extension codes exactly the shapes a CPU with SHA3 codes. The
// table without SHA3 runs the kernels of the same shapes and the same knobs, built for a core that
// has no ternary XOR.
func TestGf256NoSHA3TableMirrorsTheSHA3Table(t *testing.T) {
	const sha3Prefix = "mulNeon_"
	const noSHA3Prefix = "mulNeonNoSHA3_"
	if len(gf256NeonRows) != len(gf256NeonNoSHA3Rows) {
		t.Fatalf("the table without SHA3 holds %d rows and the SHA3 table holds %d", len(gf256NeonNoSHA3Rows), len(gf256NeonRows))
	}
	for i := range gf256NeonRows {
		a, b := &gf256NeonRows[i], &gf256NeonNoSHA3Rows[i]
		if a.inputs != b.inputs || a.outputs != b.outputs || a.bytes != b.bytes || a.cbit != b.cbit {
			t.Fatalf("row %d of the table without SHA3 covers %dx%d of %d bytes with coefficient-bit %v, where the row of the same place of the SHA3 table covers %dx%d of %d bytes with coefficient-bit %v",
				i, b.inputs, b.outputs, b.bytes, b.cbit, a.inputs, a.outputs, a.bytes, a.cbit)
		}
		if len(a.name) <= len(sha3Prefix) || a.name[:len(sha3Prefix)] != sha3Prefix {
			t.Fatalf("row %d of the SHA3 table names %s, which is no kernel of the NEON target", i, a.name)
		}
		if want := noSHA3Prefix + a.name[len(sha3Prefix):]; b.name != want {
			t.Fatalf("row %d of the table without SHA3 names %s, want the kernel of the same shape built without SHA3: %s", i, b.name, want)
		}
	}
}

// TestNeonMatrixBlocksHoldTheNibbleTables checks the coefficient argument of the table kernels of
// the NEON targets. Every block of 64 bytes holds the two tables of one coefficient. The low-nibble
// table sits at the head of the block, and the high-nibble table sits at byte 32 of the block. Each
// table is repeated to the width of the vector the target multiplies with. The invariant of the test is
// that a lookup of either nibble of a byte in its half of the block gives the product of that nibble
// with the coefficient. That is the layout the doc comments of the generated files name.
func TestNeonMatrixBlocksHoldTheNibbleTables(t *testing.T) {
	rnd := &xorshift{state: 0x2468ACE013579BDF}
	for _, vectorLen := range []int{gf256NeonVector, 16} {
		const inputs, outputs = 3, 2
		rows := make([][]byte, outputs)
		for i := range rows {
			rows[i] = rnd.bytes(inputs)
		}
		matrix := genNeonMatrix(rows, inputs, 0, outputs, vectorLen,
			make([]gf256Matrix, inputs*outputs*gf256Block))
		if len(matrix) != inputs*outputs*gf256Block {
			t.Fatalf("the argument of %dx%d holds %d bytes, want %d", inputs, outputs, len(matrix), inputs*outputs*gf256Block)
		}
		for i := 0; i < outputs; i++ {
			for j := 0; j < inputs; j++ {
				coef := rows[i][j]
				block := matrix[(j*outputs+i)*gf256Block:]
				for half := 0; half <= gf256Block/2; half += gf256Block / 2 {
					// The low-nibble table sits in the half at the head of the block and the
					// high-nibble table in the half 32 bytes into it. Each is the 16-byte table
					// repeated across the half as far as the vector length reaches, and the bytes
					// that the vector length does not reach stay empty.
					for p := 0; p < gf256Block/2; p++ {
						want := byte(0)
						if p < vectorLen {
							if half == 0 {
								want = mulTable[coef][byte(p%16)]
							} else {
								want = mulTable[coef][byte(p%16)<<4]
							}
						}
						if block[half+p] != want {
							t.Fatalf("byte %d of the half at %d of the block of %#x at vector length %d is %#x, want %#x",
								p, half, coef, vectorLen, block[half+p], want)
						}
					}
				}
			}
		}
		// The group of inputs that starts at the second one takes the coefficients of that group,
		// which is what the add argument of the builder is for.
		group := genNeonMatrix(rows, inputs-1, 1, outputs, vectorLen,
			make([]gf256Matrix, (inputs-1)*outputs*gf256Block))
		for i := 0; i < outputs; i++ {
			for j := 0; j < inputs-1; j++ {
				block := group[(j*outputs+i)*gf256Block:]
				if block[0] != mulTable[rows[i][j+1]][0] {
					t.Fatalf("the group of inputs that starts at the second one misreads the block of input %d of output %d", j, i)
				}
			}
		}
	}
}
