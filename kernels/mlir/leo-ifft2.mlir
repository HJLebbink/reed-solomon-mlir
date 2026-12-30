// The butterfly of the inverse transform: y becomes x + y, and x becomes x + c*(x + y).
func.func private @step(%px: !p, %py: !p, %t: !coef) {
  %xl, %xh = func.call @loadpair(%px) : (!p) -> (!vec, !vec)
  %yl, %yh = func.call @loadpair(%py) : (!p) -> (!vec, !vec)
  %vl, %vh = func.call @xorpair(%xl, %xh, %yl, %yh) : (!vec, !vec, !vec, !vec) -> (!vec, !vec)
  %ml, %mh = func.call @mulpair(%vl, %vh, %t) : (!vec, !vec, !coef) -> (!vec, !vec)
  %ul, %uh = func.call @xorpair(%ml, %mh, %xl, %xh) : (!vec, !vec, !vec, !vec) -> (!vec, !vec)
  func.call @storepair(%px, %ul, %uh) : (!p, !vec, !vec) -> ()
  func.call @storepair(%py, %vl, %vh) : (!p, !vec, !vec) -> ()
  return
}
