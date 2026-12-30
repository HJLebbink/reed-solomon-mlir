// The body of the Leopard kernels of two buffers. @step comes from the file of the form and codes one pair of
// data vectors of each buffer. table holds the tables of the one constant of the call.
//
// The kernel codes #pass bytes per pass and leaves the bytes after the last whole pass alone.
func.func @kernel(%x: !p, %y: !p, %table: !p, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cPass = arith.constant #pass
  %cStride = arith.constant #stride
  %t = func.call @tables(%table) : (!p) -> !coef

  %blocks = func.call @blocks(%n, %cPass) : (index, index) -> index
  scf.for %b = %c0 to %blocks step %c1 {
    %g = arith.muli %b, %cPass : index
    affine.for %u = 0 to #U() {
      %du = arith.muli %u, %cStride : index
      %o = arith.addi %g, %du : index
      %px = func.call @at(%x, %o) : (!p, index) -> !p
      %py = func.call @at(%y, %o) : (!p, index) -> !p
      func.call @step(%px, %py, %t) : (!p, !p, !coef) -> ()
    }
  }
  func.return
}
