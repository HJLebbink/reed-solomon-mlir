// The layers of leo-ifft4.mlir where c1 and c2 are zero. Only c3 multiplies, and buffer 0 stays as it is.
func.func private @step(%p0: !p, %p1: !p, %p2: !p, %p3: !p, %t1: !coef, %t2: !coef, %t3: !coef) {
  %r0l, %r0h = func.call @loadpair(%p0) : (!p) -> (!vec, !vec)
  %r1l, %r1h = func.call @loadpair(%p1) : (!p) -> (!vec, !vec)
  %r2l, %r2h = func.call @loadpair(%p2) : (!p) -> (!vec, !vec)
  %r3l, %r3h = func.call @loadpair(%p3) : (!p) -> (!vec, !vec)

  %s1l, %s1h = func.call @xorpair(%r0l, %r0h, %r1l, %r1h) : (!vec, !vec, !vec, !vec) -> (!vec, !vec)
  %dl, %dh = func.call @xorpair(%r2l, %r2h, %r3l, %r3h) : (!vec, !vec, !vec, !vec) -> (!vec, !vec)
  %m3l, %m3h = func.call @mulpair(%dl, %dh, %t3) : (!vec, !vec, !coef) -> (!vec, !vec)
  %cl, %ch = func.call @xorpair(%r2l, %r2h, %m3l, %m3h) : (!vec, !vec, !vec, !vec) -> (!vec, !vec)
  %s2l, %s2h = func.call @xorpair(%r0l, %r0h, %cl, %ch) : (!vec, !vec, !vec, !vec) -> (!vec, !vec)
  %s3l, %s3h = func.call @xorpair(%s1l, %s1h, %dl, %dh) : (!vec, !vec, !vec, !vec) -> (!vec, !vec)

  func.call @storepair(%p1, %s1l, %s1h) : (!p, !vec, !vec) -> ()
  func.call @storepair(%p2, %s2l, %s2h) : (!p, !vec, !vec) -> ()
  func.call @storepair(%p3, %s3l, %s3h) : (!p, !vec, !vec) -> ()
  return
}
