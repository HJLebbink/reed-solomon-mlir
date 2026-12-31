// butterfly runs a step of the inverse transform on the units a and b of the group g with constant c: b ^= a, then
// a ^= c*b. With on false, the constant is 0.
func.func private @butterfly(%g: !group, %a: index, %b: index, %consts: !p, %c: index, %on: i1) -> !group {
  %t = func.call @tables(%consts, %c) : (!p, index) -> !coef
  %x = vector.extract %g[%a] : !unit from !group
  %y = vector.extract %g[%b] : !unit from !group
  %y1 = arith.xori %y, %x : !unit
  %m = func.call @mulunit(%y1, %t) : (!unit, !coef) -> !unit
  %p = func.call @when(%m, %on) : (!unit, i1) -> !unit
  %x1 = arith.xori %x, %p : !unit
  %g1 = vector.insert %x1, %g [%a] : !unit into !group
  %g2 = vector.insert %y1, %g1 [%b] : !unit into !group
  return %g2 : !group
}
