// The multiply of GF(2^8) elements on the targets with GFNI.
//
// The multiply by a constant is linear over the bits of an element, whatever basis the field writes its elements
// in. One 8x8 bit matrix therefore multiplies both data vectors.

// mulpair multiplies the elements of the two vectors.
func.func private @mulpair(%dl: !vec, %dh: !vec, %t: !coef) -> (!vec, !vec) {
  %m = vector.extract %t[0] : !vec from !coef
  %l = func.call @mul(%dl, %m) : (!vec, !vec) -> !vec
  %h = func.call @mul(%dh, %m) : (!vec, !vec) -> !vec
  return %l, %h : !vec, !vec
}
