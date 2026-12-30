package reedsolomon

// The matrix options of the codec. A matrix decides the parity bytes of a shape, the shards a rebuild
// can recover, and the errors of a rebuild that cannot recover. The two codecs of the same shape and the
// same matrix therefore agree on all of them.
//
// Each of [WithCauchyMatrix], [WithPAR1Matrix] and [WithJerasureMatrix] names a matrix of its own and
// drops the matrices of the other two. The last of the three that a caller hands therefore decides the
// matrix. [WithCustomMatrix] decides the matrix over all of them, and [WithFastOneParityMatrix] only
// replaces the matrix where the shape has one parity shard.

// The matrices a matrix option names, which the config field matrix holds.
const (
	// matrixKindDefault is the Vandermonde matrix of the package, which no matrix option asks for.
	matrixKindDefault byte = iota
	matrixKindCauchy
	matrixKindPAR1
	matrixKindJerasure
)

// WithJerasureMatrix asks for the coding matrix of the Jerasure library. The matrix is a Vandermonde
// matrix scaled into the identity by column operations. Its parity part starts with an all one row, and
// its first parity column holds ones. The first parity shard of the shape is the binary exclusive-or of
// every data shard. WithJerasureMatrix decides the matrix over [WithPAR1Matrix] and [WithCauchyMatrix].
func WithJerasureMatrix() Option {
	return func(c *config) {
		c.matrix = matrixKindJerasure
	}
}

// WithPAR1Matrix asks for the coding matrix of the PAR1 format: the identity on top of a transposed
// Vandermonde matrix whose bases start at one. The first parity shard of the shape is the binary
// exclusive-or of every data shard. A square part of the parity rows can be singular. A rebuild of some
// shard sets therefore reports [errSingular], even where enough shards survived. WithPAR1Matrix decides
// the matrix over [WithJerasureMatrix] and [WithCauchyMatrix].
func WithPAR1Matrix() Option {
	return func(c *config) {
		c.matrix = matrixKindPAR1
	}
}

// WithCauchyMatrix asks for the Cauchy matrix: the identity on top of a Cauchy matrix, whose entry at
// r and c is 1 over the exclusive-or of r and c. WithCauchyMatrix decides the parity bytes and the
// recovery of a shape. Every square part of the Cauchy matrix can be inverted, so a shape of this matrix
// can lose any of its shards. WithCauchyMatrix decides the matrix over [WithJerasureMatrix] and
// [WithPAR1Matrix].
func WithCauchyMatrix() Option {
	return func(c *config) {
		c.matrix = matrixKindCauchy
	}
}

// WithFastOneParityMatrix asks that the one parity shard of a shape hold the binary exclusive-or of the
// data shards. The matrix of the shape then has one parity row of ones, so the coding multiplies every
// data shard by the coefficient one. Where the shape has more parity shards the option asks for nothing,
// and the matrix of the shape stays that of the other matrix options.
func WithFastOneParityMatrix() Option {
	return func(c *config) {
		c.fastOneParity = true
	}
}

// WithCustomMatrix asks that the parity rows of the shape be the rows of customMatrix, counted from its
// head, with the identity above them as always. The rows let a caller code with the matrix of another
// library, or code a scheme of its own, such as a locally reconstructible code. New copies the rows, so
// the caller may reuse the slices afterwards.
//
// WithCustomMatrix returns [errCustomRows] when customMatrix holds fewer rows than the parity shards of
// the shape. WithCustomMatrix returns [errCustomCols] when one of the rows it needs holds fewer
// coefficients than the data shards. A hand-written matrix can have rows that do not determine the
// block, which a rebuild answers with [errSingular].
func WithCustomMatrix(customMatrix [][]byte) Option {
	return func(c *config) {
		c.custom = customMatrix
	}
}

// codingMatrix returns the coding matrix of a shape as cfg chose it, with the data rows above the
// parity rows. [New] calls it only for a shape with at least one parity shard.
func codingMatrix(cfg *config, dataShards, totalShards int) (matrix, error) {
	switch {
	case cfg.custom != nil:
		return buildMatrixCustom(cfg.custom, dataShards, totalShards)
	case cfg.fastOneParity && totalShards == dataShards+1:
		// The first parity row of the PAR1 format is all ones, which codes the binary exclusive-or.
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
