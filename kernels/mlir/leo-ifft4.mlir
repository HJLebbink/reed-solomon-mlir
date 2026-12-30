// Two layers of the inverse transform: the butterfly of leo-ifft2.mlir on the buffers 0 and 1 with c1 and on 2
// and 3 with c3, and then on 0 and 2 and on 1 and 3 with c2.
func.func private @step(%p0: !p, %p1: !p, %p2: !p, %p3: !p, %t1: !coef, %t2: !coef, %t3: !coef) {
  %r0l, %r0h = func.call @loadpair(%p0) : (!p) -> (!vec, !vec)
  %r1l, %r1h = func.call @loadpair(%p1) : (!p) -> (!vec, !vec)
  %r2l, %r2h = func.call @loadpair(%p2) : (!p) -> (!vec, !vec)
  %r3l, %r3h = func.call @loadpair(%p3) : (!p) -> (!vec, !vec)

  %bl, %bh = func.call @xorpair(%r0l, %r0h, %r1l, %r1h) : (!vec, !vec, !vec, !vec) -> (!vec, !vec)
  %dl, %dh = func.call @xorpair(%r2l, %r2h, %r3l, %r3h) : (!vec, !vec, !vec, !vec) -> (!vec, !vec)
  %m1l, %m1h = func.call @mulpair(%bl, %bh, %t1) : (!vec, !vec, !coef) -> (!vec, !vec)
  %al, %ah = func.call @xorpair(%r0l, %r0h, %m1l, %m1h) : (!vec, !vec, !vec, !vec) -> (!vec, !vec)
  %m3l, %m3h = func.call @mulpair(%dl, %dh, %t3) : (!vec, !vec, !coef) -> (!vec, !vec)
  %cl, %ch = func.call @xorpair(%r2l, %r2h, %m3l, %m3h) : (!vec, !vec, !vec, !vec) -> (!vec, !vec)

  %s2l, %s2h = func.call @xorpair(%al, %ah, %cl, %ch) : (!vec, !vec, !vec, !vec) -> (!vec, !vec)
  %s3l, %s3h = func.call @xorpair(%bl, %bh, %dl, %dh) : (!vec, !vec, !vec, !vec) -> (!vec, !vec)
  %m2l, %m2h = func.call @mulpair(%s2l, %s2h, %t2) : (!vec, !vec, !coef) -> (!vec, !vec)
  %n2l, %n2h = func.call @mulpair(%s3l, %s3h, %t2) : (!vec, !vec, !coef) -> (!vec, !vec)
  %s0l, %s0h = func.call @xorpair(%al, %ah, %m2l, %m2h) : (!vec, !vec, !vec, !vec) -> (!vec, !vec)
  %s1l, %s1h = func.call @xorpair(%bl, %bh, %n2l, %n2h) : (!vec, !vec, !vec, !vec) -> (!vec, !vec)

  func.call @storepair(%p0, %s0l, %s0h) : (!p, !vec, !vec) -> ()
  func.call @storepair(%p1, %s1l, %s1h) : (!p, !vec, !vec) -> ()
  func.call @storepair(%p2, %s2l, %s2h) : (!p, !vec, !vec) -> ()
  func.call @storepair(%p3, %s3l, %s3h) : (!p, !vec, !vec) -> ()
  return
}
