// The multiply of a unit in GF(2^16) with data vectors of at most 32 bytes.
//
// Each byte of a product depends on both bytes of the element, so a constant has four parts. Parts 0 and 1 give the
// low byte of the product from the low and the high byte of the element. Parts 2 and 3 give the high byte.
func.func private @mulunit(%d: !unit, %t: !coef) -> !unit {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %cHalf = arith.constant #halfrows
  %rows = vector.shape_cast %d : !unit to !rows
  %all = affine.for %k = 0 to #H() iter_args(%at = %rows) -> !rows {
    %j = arith.addi %k, %cHalf : index
    %l = vector.extract %rows[%k] : !vec from !rows
    %h = vector.extract %rows[%j] : !vec from !rows
    %l0 = func.call @part(%l, %t, %c0) : (!vec, !coef, index) -> !vec
    %l1 = func.call @part(%h, %t, %c1) : (!vec, !coef, index) -> !vec
    %h0 = func.call @part(%l, %t, %c2) : (!vec, !coef, index) -> !vec
    %h1 = func.call @part(%h, %t, %c3) : (!vec, !coef, index) -> !vec
    %ml = arith.xori %l0, %l1 : !vec
    %mh = arith.xori %h0, %h1 : !vec
    %r0 = vector.insert %ml, %at [%k] : !vec into !rows
    %r1 = vector.insert %mh, %r0 [%j] : !vec into !rows
    affine.yield %r1 : !rows
  }
  %u = vector.shape_cast %all : !rows to !unit
  return %u : !unit
}
