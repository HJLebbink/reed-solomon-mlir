package reedsolomon

// The coding of a matrix whose every coefficient is one.
//
// A coding call multiplies each input by one coefficient per output. Where the call has one input, every
// coefficient is 1, and the call clears its outputs, no multiply is left to do. A row of ones times that
// input is that input, and each output is a copy of the input. The default matrix of a shape of one data
// shard and any count of parity shards is coded this way. The parity rows of that matrix are [1] and the
// inverse of [1] is [1], so a rebuild of that shape is coded this way too. Which matrix a shape has is
// the codec's business and not this file's: the answer below reads only the coefficients a call was
// handed.
//
// A coding of ones that adds into its outputs stays with the kernel, and so does a coding of ones over
// several inputs. On the machine this package is tuned on, the binary XOR of two shards as a Go loop is
// slow. The loop reaches a fifth of the rate of the vector multiply-add that the kernels of those shapes
// are. The coding of a matrix of several ones is therefore left where the bytes are already moved in
// vectors. Only the copy beats a kernel, because a copy reaches the move rate of the machine.
//
// The coding layer makes the call, so the coding layer is where the answer sits. [reedSolomon.code] and
// [reedSolomon.codeMatrix] are the two places a coding call of the package is made. Each of the two holds
// the coefficients and the shard lists of the whole call in hand. The answer therefore costs one read of
// the coefficients rather than one read per byte range. A kernel is told a range and one matrix only. The
// same answer below the kernel would repeat per range of the call, and every kernel family would have to
// repeat it.
//
// The bytes are the bytes the kernel would have written. The range is cut to the shorter of the input and
// the output the copy fills. The portable kernel of [tableKernel.code] stops at the same place.

// onesCoding reports whether the coding of coefs over inputs into outputs is a set of plain copies. That
// is the case where the call has one input, clears its outputs, and has the coefficient 1 for every
// output. coefs holds the coefficients flat and row-major, one row per output, as the kernel interface
// takes them.
func onesCoding(coefs []byte, inputs, outputs [][]byte, clear bool) bool {
	if !clear || len(inputs) != 1 || len(outputs) == 0 || len(coefs) != len(outputs) {
		return false
	}
	for _, coef := range coefs {
		if coef != 1 {
			return false
		}
	}
	return true
}

// codeOnes copies the one input of a coding of ones into every output over the bytes [start, stop) of
// every shard. [onesCoding] checked every coefficient of that coding. With one input there is nothing to
// add, so a call that does not clear its outputs never reaches codeOnes. Adding the input into what stands
// in the output is the kernel's business.
func codeOnes(inputs, outputs [][]byte, start, stop int) {
	input := inputs[0]
	for _, output := range outputs {
		n := codingEnd(output, input, start, stop)
		if n > start {
			copy(output[start:n], input[start:n])
		}
	}
}

// codingEnd is where a coding of one input into one output stops. The stop is the lower of the end of the
// range and the length of the shorter of the two shards. A coding of a block is given shards that all
// hold the block, and the portable kernel of [tableKernel.code] stops at the same place. A call that
// hands a shorter shard than the range names codes the bytes the two shards share and no byte beyond.
func codingEnd(output, input []byte, start, stop int) int {
	return min(stop, len(output), len(input))
}
