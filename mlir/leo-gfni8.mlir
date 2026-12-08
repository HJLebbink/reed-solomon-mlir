// The multiply of the Leopard body of the GF(2^8) kernels of the two GFNI targets, beside the reads
// and the writes of leo-shard.mlir and the table entry and the affine transform of leo-gfni.mlir.
//
// A shard of a GF(2^8) codec holds one byte per element and no split, so the two data vectors one
// group of the body holds are two runs of elements of the shard. A multiply by one constant is
// linear over the bits of an element, so it is one 8x8 bit matrix applied to every byte, whatever
// basis the field writes its elements in: the table of the constant holds that one matrix, which is
// entry 0 of the table set and the operand of one affine transform. The Cantor basis of the Leopard
// field needs no special treatment here, because the matrix is read out of the multiply row of the
// constant itself.
//
// The two vectors of a group take the same matrix, and no sum of two contributions follows, as it
// does for a split element of GF(2^16): one transform answers the product of a whole vector.

// mulpair multiplies each of the two vectors of one group of elements, %dLo and %dHi, by the one
// matrix of the constant of the call and returns the product of each.
func.func private @mulpair(%dLo: !vec, %dHi: !vec, %t: !coef) -> (!vec, !vec) {
  %m = vector.extract %t[0] : !vec from !coef
  %pLo = func.call @affine(%dLo, %m) : (!vec, !vec) -> !vec
  %pHi = func.call @affine(%dHi, %m) : (!vec, !vec) -> !vec
  return %pLo, %pHi : !vec, !vec
}
