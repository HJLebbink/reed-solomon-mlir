// The multiply of GF(2^16) elements on the targets without GFNI.
//
// An element is four groups of four bits, and each byte of a product depends on all four. A constant is
// therefore eight tables of 16 products. Tables 0 to 3 give the low byte of the product from groups 0 to 3, and
// tables 4 to 7 give the high byte. Groups 0 and 1 are the low byte of the element, and groups 2 and 3 the high
// one. The two tables of one byte are the coefficient that @mul of nibble.mlir reads.

// mulpair multiplies the elements whose low bytes are dl and whose high bytes are dh.
func.func private @mulpair(%dl: !vec, %dh: !vec, %t: !coef) -> (!vec, !vec) {
  %all = vector.shape_cast %t : !coef to !pairs
  %a = vector.extract %all[0] : !pair from !pairs
  %b = vector.extract %all[1] : !pair from !pairs
  %c = vector.extract %all[2] : !pair from !pairs
  %d = vector.extract %all[3] : !pair from !pairs
  %l0 = func.call @mul(%dl, %a) : (!vec, !pair) -> !vec
  %l1 = func.call @mul(%dh, %b) : (!vec, !pair) -> !vec
  %h0 = func.call @mul(%dl, %c) : (!vec, !pair) -> !vec
  %h1 = func.call @mul(%dh, %d) : (!vec, !pair) -> !vec
  %l = arith.xori %l0, %l1 : !vec
  %h = arith.xori %h0, %h1 : !vec
  return %l, %h : !vec, !vec
}
