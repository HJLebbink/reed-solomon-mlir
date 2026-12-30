// The body of the Leopard kernels of four buffers, which run two layers of a transform in one pass.
//
// The transform runs a group of four buffers through a layer of stride d and a layer of stride 2d. That is four
// butterflies of two buffers. This kernel reads and writes each buffer once instead of twice.
//
// shards is an array of four Go slice headers. consts holds the tables of three constants, one behind the other:
// c1 of buffers 0 and 1, c2 of both pairs that stand 2d apart, and c3 of buffers 2 and 3. @step comes from the
// file of the form and codes one pair of data vectors of each buffer.
func.func @kernel(%shards: !p, %consts: !p, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %cPass = arith.constant #pass
  %cStride = arith.constant #stride

  // The 64-bit words of one constant.
  %cWords = arith.constant #words
  %cWords2 = arith.muli %cWords, %c2 : index
  %at2 = func.call @at8(%consts, %cWords) : (!p, index) -> !p
  %at3 = func.call @at8(%consts, %cWords2) : (!p, index) -> !p
  %t1 = func.call @tables(%consts) : (!p) -> !coef
  %t2 = func.call @tables(%at2) : (!p) -> !coef
  %t3 = func.call @tables(%at3) : (!p) -> !coef

  %p0 = func.call @slice(%shards, %c0) : (!p, index) -> !p
  %p1 = func.call @slice(%shards, %c1) : (!p, index) -> !p
  %p2 = func.call @slice(%shards, %c2) : (!p, index) -> !p
  %p3 = func.call @slice(%shards, %c3) : (!p, index) -> !p

  %blocks = func.call @blocks(%n, %cPass) : (index, index) -> index
  scf.for %b = %c0 to %blocks step %c1 {
    %g = arith.muli %b, %cPass : index
    affine.for %u = 0 to #U() {
      %du = arith.muli %u, %cStride : index
      %o = arith.addi %g, %du : index
      %a0 = func.call @at(%p0, %o) : (!p, index) -> !p
      %a1 = func.call @at(%p1, %o) : (!p, index) -> !p
      %a2 = func.call @at(%p2, %o) : (!p, index) -> !p
      %a3 = func.call @at(%p3, %o) : (!p, index) -> !p
      func.call @step(%a0, %a1, %a2, %a3, %t1, %t2, %t3) : (!p, !p, !p, !p, !coef, !coef, !coef) -> ()
    }
  }
  func.return
}
