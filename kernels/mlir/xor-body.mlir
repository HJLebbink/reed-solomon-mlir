// The loop of the kernels that XOR two buffers. xor-to.mlir and xor-into.mlir hold the two kernels.
//
// xor writes the XOR of the buffers left and right into dst, #pass bytes at a time. dst may be one of the two.
func.func private @xor(%dst: !p, %left: !p, %right: !p, %n: index) {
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
      %l = func.call @load(%left, %o, %n) : (!p, index, index) -> !vec
      %r = func.call @load(%right, %o, %n) : (!p, index, index) -> !vec
      %s = arith.xori %l, %r : !vec
      func.call @store(%dst, %o, %s, %n) : (!p, index, !vec, index) -> ()
    }
  }
  return
}
