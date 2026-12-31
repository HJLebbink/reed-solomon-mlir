// Two layers of the forward transform, on a group of four buffers. The first layer pairs the buffers across the halves,
// with constant 1. The second one pairs the neighbors, with the constants 0 and 2.
//
// Without #first, the constants 0 and 1 are 0. The first block of a transform has them.
func.func private @step(%g: !group, %consts: !p) -> !group {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %first = arith.constant #first
  %yes = arith.constant true
  %g1 = func.call @butterfly(%g, %c0, %c2, %consts, %c1, %first) : (!group, index, index, !p, index, i1) -> !group
  %g2 = func.call @butterfly(%g1, %c1, %c3, %consts, %c1, %first) : (!group, index, index, !p, index, i1) -> !group
  %g3 = func.call @butterfly(%g2, %c0, %c1, %consts, %c0, %first) : (!group, index, index, !p, index, i1) -> !group
  %g4 = func.call @butterfly(%g3, %c2, %c3, %consts, %c2, %yes) : (!group, index, index, !p, index, i1) -> !group
  return %g4 : !group
}
