package reedsolomon

import "slices"

// The coding of a matrix whose every coefficient is one, over one input, as a copy.
//
// The default matrix of a shape of one data shard is such a matrix, and so is the matrix of a rebuild of that
// shape. A coding of ones over several inputs, or one that adds into its outputs, stays with the kernel: only a
// copy beats a vector multiply-add.

// onesCoding reports whether a coding writes plain copies of its one input. coefs holds the coefficients flat
// and row-major, one row per output.
func onesCoding(coefs []byte, inputs [][]byte, clear bool) bool {
	return clear && len(inputs) == 1 && !slices.ContainsFunc(coefs, func(coef byte) bool { return coef != 1 })
}

// codeOnes copies the input into every output over the bytes [start, stop).
func codeOnes(input []byte, outputs [][]byte, start, stop int) {
	for _, output := range outputs {
		copy(output[start:stop], input[start:stop])
	}
}
