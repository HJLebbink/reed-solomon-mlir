// The multiply of GF(2^8) elements on the targets without GFNI. A constant is the two tables of 16 products that
// @mul of nibble.mlir reads.

// mulpair multiplies the elements of the two vectors.
func.func private @mulpair(%dl: !vec, %dh: !vec, %t: !coef) -> (!vec, !vec) {
  %l = func.call @mul(%dl, %t) : (!vec, !coef) -> !vec
  %h = func.call @mul(%dh, %t) : (!vec, !coef) -> !vec
  return %l, %h : !vec, !vec
}
