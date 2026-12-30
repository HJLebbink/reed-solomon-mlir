// The butterfly of the forward transform: x becomes x + c*y, and y becomes y + the new x.
func.func private @step(%px: !p, %py: !p, %t: !coef) {
  %xl, %xh = func.call @loadpair(%px) : (!p) -> (!vec, !vec)
  %yl, %yh = func.call @loadpair(%py) : (!p) -> (!vec, !vec)
  %ml, %mh = func.call @mulpair(%yl, %yh, %t) : (!vec, !vec, !coef) -> (!vec, !vec)
  %ul, %uh = func.call @xorpair(%ml, %mh, %xl, %xh) : (!vec, !vec, !vec, !vec) -> (!vec, !vec)
  func.call @storepair(%px, %ul, %uh) : (!p, !vec, !vec) -> ()
  %vl, %vh = func.call @xorpair(%ul, %uh, %yl, %yh) : (!vec, !vec, !vec, !vec) -> (!vec, !vec)
  func.call @storepair(%py, %vl, %vh) : (!p, !vec, !vec) -> ()
  return
}
