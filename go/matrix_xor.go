package reedsolomon

// buildMatrixXor returns the coding matrix of a shape with a single parity shard. The parity shard
// is the binary exclusive-or of every data shard, so the matrix is the identity on top of one row of
// ones. [WithFastOneParityMatrix] asks for that matrix, and only for a shape with one parity shard,
// so the function takes the data shards and knows the row count.
func buildMatrixXor(dataShards int) matrix {
	m := make(matrix, dataShards+1)
	for r := 0; r < dataShards; r++ {
		row := make([]byte, dataShards)
		row[r] = 1
		m[r] = row
	}
	parity := make([]byte, dataShards)
	for c := range parity {
		parity[c] = 1
	}
	m[dataShards] = parity
	return m
}
