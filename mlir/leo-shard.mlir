// The reads and the writes of the sides of the blocks of a shard, which every target of the Leopard
// body shares.
//
// The lower command builds a kernel from six files. The order is common.mlir, the file of the
// target, the body, this file, the hooks of the target, and the multiply of the field. @loadv and
// @storev of the block loop therefore come from the file of the target, and this file adds
// @shardload and @shardstore. The hooks name the vector types that the body defines, so the lower
// command reads the hooks after the body.
//
// A shard of a GF(2^16) Leopard codec holds the low bytes of the elements of a block in one run of
// 32 bytes. The high bytes of those elements stand in the 32 bytes above that run. A shard of a
// GF(2^8) codec holds its bytes in one run. The distance between the two sides of a block and the
// bytes one load of a side reads are therefore knobs of the family. A data vector the width of one
// load is that load. A wider data vector is put together of the same side of as many blocks as the
// vector is wide.
//
// The lower command writes three values into the lines marked below. The values are the bytes of
// one side, the count of the sides one data vector spans, and the distance between the two sides.
//
//   hvec     the type of one side of one block of a shard, as one load reads it.
//   htab     the span of one data vector: the sides of the blocks it covers, one above the other.
//   span     the count of those sides.
//   hW       the bytes between the two sides of one block of a shard. That count is half the
//            distance between the same side of two blocks of the shard.

!hvec = vector<32 x i8> // leo:hvec
!htab = vector<1 x 32 x i8> // leo:htab

// shardload returns the data vector of one side of the blocks that begin at p. The side is the low
// bytes of the elements at side 0, and the high bytes of them at side 1. The two sides of a block
// stand %cH bytes apart, and the same side of the next block stands twice that far away. The sides
// a wide data vector is made of therefore do not stand next to each other in the shard.
func.func private @shardload(%p: !p, %side: index) -> !vec {
  %c2 = arith.constant 2 : index
  %cH = arith.constant 32 : index // leo:hW
  %zero = arith.constant dense<0> : !htab
  %t = affine.for %s = 0 to 1 iter_args(%a = %zero) -> !htab { // leo:span
    %below = arith.muli %s, %c2 : index
    %o = arith.muli %below, %cH : index
    %into = arith.muli %side, %cH : index
    %at = arith.addi %o, %into : index
    %q = func.call @at(%p, %at) : (!p, index) -> !p
    %v = ptr.load %q alignment = 1 : !p -> !hvec
    %r = vector.insert %v, %a [%s] : !hvec into !htab
    affine.yield %r : !htab
  }
  %v = vector.shape_cast %t : !htab to !vec
  return %v : !vec
}

// shardstore writes the data vector of one side of the blocks that begin at p. The write is the
// read of shardload turned around. The vector is the sides of the blocks the vector spans, and each
// side goes back to the address the side was read from.
func.func private @shardstore(%p: !p, %side: index, %v: !vec) {
  %c2 = arith.constant 2 : index
  %cH = arith.constant 32 : index // leo:hW
  %t = vector.shape_cast %v : !vec to !htab
  affine.for %s = 0 to 1 { // leo:span
    %below = arith.muli %s, %c2 : index
    %o = arith.muli %below, %cH : index
    %into = arith.muli %side, %cH : index
    %at = arith.addi %o, %into : index
    %q = func.call @at(%p, %at) : (!p, index) -> !p
    %h = vector.extract %t[%s] : !hvec from !htab
    ptr.store %h, %q alignment = 1 : !hvec, !p
  }
  return
}
