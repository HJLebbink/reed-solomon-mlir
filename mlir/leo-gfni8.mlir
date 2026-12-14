// The multiply of the Leopard body of the GF(2^8) kernels of the two GFNI targets. The reads and
// the writes come from leo-shard.mlir, and the table entry and the affine transform come from
// leo-gfni.mlir.
//
// A shard of a GF(2^8) codec holds one byte per element and no split. The two data vectors one
// group of the body holds are therefore two runs of elements of the shard. A multiply by one
// constant is linear over the bits of an element, so the multiply is one 8x8 bit matrix applied to
// every byte. This holds whatever basis the field writes its elements in. The table of the constant
// holds that one matrix, and the matrix is entry 0 of the table set and the operand of one affine
// transform. The Cantor basis of the Leopard field needs no special treatment here, because the
// matrix is read out of the multiply row of the constant itself.
//
// The two vectors of a group take the same matrix, and no sum of two contributions follows. A split
// element of GF(2^16) does need such a sum. One transform answers the product of a whole vector of
// this family.

// mulpair multiplies each of the two vectors of one group of elements, %dLo and %dHi, by the one
// matrix of the constant of the call. mulpair returns the product of each vector.
func.func private @mulpair(%dLo: !vec, %dHi: !vec, %t: !coef) -> (!vec, !vec) {
  %m = vector.extract %t[0] : !vec from !coef
  %pLo = func.call @affine(%dLo, %m) : (!vec, !vec) -> !vec
  %pHi = func.call @affine(%dHi, %m) : (!vec, !vec) -> !vec
  return %pLo, %pHi : !vec, !vec
}
