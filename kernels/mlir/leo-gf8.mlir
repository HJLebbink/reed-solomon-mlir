// The multiply of a unit in GF(2^8). A constant has one part.
func.func private @mulunit(%d: !unit, %t: !coef) -> !unit {
  %c0 = arith.constant 0 : index
  %rows = vector.shape_cast %d : !unit to !rows
  %all = affine.for %k = 0 to #P() iter_args(%at = %rows) -> !rows {
    %v = vector.extract %rows[%k] : !vec from !rows
    %m = func.call @part(%v, %t, %c0) : (!vec, !coef, index) -> !vec
    %r = vector.insert %m, %at [%k] : !vec into !rows
    affine.yield %r : !rows
  }
  %u = vector.shape_cast %all : !rows to !unit
  return %u : !unit
}
