// One layer of either transform, on a group of two buffers.
func.func private @step(%g: !group, %consts: !p) -> !group {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %on = arith.constant true
  %r = func.call @butterfly(%g, %c0, %c1, %consts, %c0, %on) : (!group, index, index, !p, index, i1) -> !group
  return %r : !group
}
