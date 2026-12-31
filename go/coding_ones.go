package reedsolomon

import "slices"

// With one data shard, the default matrix holds only ones, so every parity shard is a copy of the data shard. A copy is
// faster than any kernel.

// onesCoding reports whether a call only copies its one input into its outputs.
func onesCoding(coefs []byte, inputs [][]byte, clear bool) bool {
	return clear && len(inputs) == 1 && !slices.ContainsFunc(coefs, func(coef byte) bool { return coef != 1 })
}

func codeOnes(input []byte, outputs [][]byte, start, stop int) {
	for _, output := range outputs {
		copy(output[start:stop], input[start:stop])
	}
}
