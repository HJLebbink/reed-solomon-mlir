// The Leopard kernel that multiplies the buffer in by the constant at matrix into the buffer out. n is a multiple of 64.
func.func @kernel(%matrix: !p, %in: !p, %out: !p, %n: index) {
  %c0 = arith.constant 0 : index
  %cPass = arith.constant #pass
  %t = func.call @tables(%matrix, %c0) : (!p, index) -> !coef
  scf.for %o = %c0 to %n step %cPass {
    %u = func.call @load(%in, %o) : (!p, index) -> !unit
    %r = func.call @mulunit(%u, %t) : (!unit, !coef) -> !unit
    func.call @store(%out, %o, %r) : (!p, index, !unit) -> ()
  }
  func.return
}
