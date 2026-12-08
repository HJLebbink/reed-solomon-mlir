// The multiply of the Leopard body of the GF(2^16) kernels of the two GFNI targets, beside the reads
// and the writes of leo-shard.mlir and the table entry and the affine transform of leo-gfni.mlir.
//
// A multiply over GF(2^16) by a fixed constant is linear over the bits of the element, so it is a
// pair of 8x8 bit matrices per byte of the product. The split layout of a shard puts the low bytes of
// the elements in one data vector and their high bytes in another, and the low byte of a product
// depends on both bytes of an element, so one constant is four matrices and the product of a vector is
// the XOR of two transforms.
//
// The table set of one constant of the family is those four matrices, in the order the four affine
// transforms of the loop read them.

// mulpair multiplies the split vectors of one group of elements (%dLo, %dHi) by the four matrices of
// one constant and returns the low bytes and the high bytes of the products: the low byte takes the
// matrices A and B, the high byte C and D, and the two contributions of each are added, which is the
// field sum.
func.func private @mulpair(%dLo: !vec, %dHi: !vec, %t: !coef) -> (!vec, !vec) {
  %a = vector.extract %t[0] : !vec from !coef
  %b = vector.extract %t[1] : !vec from !coef
  %c = vector.extract %t[2] : !vec from !coef
  %d = vector.extract %t[3] : !vec from !coef

  %lo0 = func.call @affine(%dLo, %a) : (!vec, !vec) -> !vec
  %lo1 = func.call @affine(%dHi, %b) : (!vec, !vec) -> !vec
  %hi0 = func.call @affine(%dLo, %c) : (!vec, !vec) -> !vec
  %hi1 = func.call @affine(%dHi, %d) : (!vec, !vec) -> !vec

  %pLo = arith.xori %lo0, %lo1 : !vec
  %pHi = arith.xori %hi0, %hi1 : !vec
  return %pLo, %pHi : !vec, !vec
}
