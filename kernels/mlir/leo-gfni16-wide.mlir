// The multiply of a unit in GF(2^16) with data vectors of 64 bytes, for the target with GFNI and AVX-512.
//
// A constant is the four parts of leo-gf16.mlir. One data vector holds the unit, with the low bytes of the elements in
// its low half and their high bytes in its high half. Each half of a product needs both halves: the parts 0 and 3
// multiply the data as it stands, and the parts 1 and 2 multiply it with its halves swapped.
func.func private @mulunit(%d: !unit, %t: !coef) -> !unit {
  %w = vector.bitcast %d : !unit to !words
  %s = vector.shuffle %w, %w [4, 5, 6, 7, 0, 1, 2, 3] : !words, !words
  %swapped = vector.bitcast %s : !words to !unit
  %t0 = vector.extract %t[0] : !vec from !coef
  %t1 = vector.extract %t[1] : !vec from !coef
  %t2 = vector.extract %t[2] : !vec from !coef
  %t3 = vector.extract %t[3] : !vec from !coef
  %t03 = func.call @halves(%t0, %t3) : (!vec, !vec) -> !vec
  %t12 = func.call @halves(%t1, %t2) : (!vec, !vec) -> !vec
  %x = func.call @mul(%d, %t03) : (!vec, !vec) -> !vec
  %y = func.call @mul(%swapped, %t12) : (!vec, !vec) -> !vec
  %r = arith.xori %x, %y : !vec
  return %r : !unit
}

// halves returns the low half of l and the high half of h.
func.func private @halves(%l: !vec, %h: !vec) -> !vec {
  %a = vector.bitcast %l : !vec to !words
  %b = vector.bitcast %h : !vec to !words
  %v = vector.shuffle %a, %b [0, 1, 2, 3, 12, 13, 14, 15] : !words, !words
  %r = vector.bitcast %v : !words to !vec
  return %r : !vec
}
