// The kernel that XORs the buffer src into the buffer dst, #pass bytes at a time.
func.func @kernel(%dst: !p, %src: !p, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cPass = arith.constant #pass
  %cWidth = arith.constant #width

  %blocks = func.call @blocks(%n, %cPass) : (index, index) -> index
  scf.for %b = %c0 to %blocks step %c1 {
    %g = arith.muli %b, %cPass : index
    affine.for %u = 0 to #U() {
      %du = arith.muli %u, %cWidth : index
      %o = arith.addi %g, %du : index
      %d = func.call @load(%dst, %o, %n) : (!p, index, index) -> !vec
      %s = func.call @load(%src, %o, %n) : (!p, index, index) -> !vec
      %x = arith.xori %d, %s : !vec
      func.call @store(%dst, %o, %x, %n) : (!p, index, !vec, index) -> ()
    }
  }
  func.return
}
