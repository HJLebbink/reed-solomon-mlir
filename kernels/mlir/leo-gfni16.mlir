// The multiply of GF(2^16) elements on the targets with GFNI.
//
// The multiply by a constant is linear over the bits of an element, and each byte of a product depends on both
// bytes of the element. A constant is therefore four 8x8 bit matrices. Matrices 0 and 1 give the low byte of
// the product from the low and the high byte of the element. Matrices 2 and 3 give the high byte.

// mulpair multiplies the elements whose low bytes are dl and whose high bytes are dh.
func.func private @mulpair(%dl: !vec, %dh: !vec, %t: !coef) -> (!vec, !vec) {
  %a = vector.extract %t[0] : !vec from !coef
  %b = vector.extract %t[1] : !vec from !coef
  %c = vector.extract %t[2] : !vec from !coef
  %d = vector.extract %t[3] : !vec from !coef
  %l0 = func.call @mul(%dl, %a) : (!vec, !vec) -> !vec
  %l1 = func.call @mul(%dh, %b) : (!vec, !vec) -> !vec
  %h0 = func.call @mul(%dl, %c) : (!vec, !vec) -> !vec
  %h1 = func.call @mul(%dh, %d) : (!vec, !vec) -> !vec
  %l = arith.xori %l0, %l1 : !vec
  %h = arith.xori %h0, %h1 : !vec
  return %l, %h : !vec, !vec
}
