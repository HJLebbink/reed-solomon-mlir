package reedsolomon

// Encoder and decoder must use the same matrix, because the matrix decides the parity bytes. The last matrix option
// wins. [WithCustomMatrix] wins over all others, and [WithFastOneParityMatrix] over the rest where it applies.

// The values of [config.matrix].
const (
	// matrixKindDefault is the Vandermonde matrix.
	matrixKindDefault byte = iota
	matrixKindCauchy
	matrixKindPAR1
	matrixKindJerasure
)

// WithJerasureMatrix takes the matrix of the Jerasure library. The first parity shard is the XOR of the data shards.
func WithJerasureMatrix() Option {
	return func(c *config) {
		c.matrix = matrixKindJerasure
	}
}

// WithPAR1Matrix takes the matrix of the PAR1 format. The first parity shard is the XOR of the data shards.
//
// This matrix cannot repair every loss. Some sets of lost shards give an error even though enough shards are left.
func WithPAR1Matrix() Option {
	return func(c *config) {
		c.matrix = matrixKindPAR1
	}
}

// WithCauchyMatrix takes a Cauchy matrix. It repairs any loss of up to as many shards as there are parity shards, as
// the default matrix does.
func WithCauchyMatrix() Option {
	return func(c *config) {
		c.matrix = matrixKindCauchy
	}
}

// WithFastOneParityMatrix makes the parity shard the XOR of the data shards when the shape has exactly one. It has no
// effect on other shapes.
func WithFastOneParityMatrix() Option {
	return func(c *config) {
		c.fastOneParity = true
	}
}

// WithCustomMatrix takes the parity rows from the caller. customMatrix has a row per parity shard and in it a
// coefficient per data shard. [New] returns an error when a row or a coefficient is missing, and ignores what is too
// much. It copies the rows.
//
// New does not check that the matrix can repair every loss. A rebuild returns an error where it cannot.
func WithCustomMatrix(customMatrix [][]byte) Option {
	return func(c *config) {
		c.custom = customMatrix
	}
}

func codingMatrix(cfg *config, dataShards, totalShards int) (matrix, error) {
	switch {
	case cfg.custom != nil:
		return buildMatrixCustom(cfg.custom, dataShards, totalShards)
	case cfg.fastOneParity && totalShards == dataShards+1:
		// The first parity row of PAR1 is all ones.
		return buildMatrixPar1(dataShards, totalShards), nil
	case cfg.matrix == matrixKindCauchy:
		return buildMatrixCauchy(dataShards, totalShards), nil
	case cfg.matrix == matrixKindPAR1:
		return buildMatrixPar1(dataShards, totalShards), nil
	case cfg.matrix == matrixKindJerasure:
		return buildMatrixJerasure(dataShards, totalShards)
	}
	return buildMatrix(dataShards, totalShards), nil
}
