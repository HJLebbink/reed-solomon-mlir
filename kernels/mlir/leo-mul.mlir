// The multiply of a buffer by a constant: x becomes c*y.
func.func private @step(%px: !p, %py: !p, %t: !coef) {
  %yl, %yh = func.call @loadpair(%py) : (!p) -> (!vec, !vec)
  %ml, %mh = func.call @mulpair(%yl, %yh, %t) : (!vec, !vec, !coef) -> (!vec, !vec)
  func.call @storepair(%px, %ml, %mh) : (!p, !vec, !vec) -> ()
  return
}
