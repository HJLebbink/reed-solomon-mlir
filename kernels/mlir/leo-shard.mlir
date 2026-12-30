// What every Leopard kernel shares: the reads and writes of a shard, the sum of two pairs of data vectors, and
// the tables of a constant.
//
// A shard of a GF(2^16) codec holds its elements split. In a block of 64 bytes, bytes 0 to 31 are the low bytes
// of 32 elements, and bytes 32 to 63 are the high bytes of the same elements. A kernel therefore works on two
// data vectors at a time: side 0 holds low bytes and side 1 holds high bytes. A shard of a GF(2^8) codec holds
// one byte per element, and its two sides are two data vectors that stand next to each other.
//
// #gap is the distance between the two sides. A data vector wider than one side is the same side of #S blocks,
// which stand twice that distance apart. !side is one side of one block, and !sides holds #S of them.

// loadside returns the data vector of one side of the blocks at p.
func.func private @loadside(%p: !p, %side: index) -> !vec {
  %none = arith.constant dense<0> : !sides
  %t = affine.for %s = 0 to #S() iter_args(%a = %none) -> !sides {
    %q = func.call @sideat(%p, %side, %s) : (!p, index, index) -> !p
    %v = ptr.load %q alignment = 1 : !p -> !side
    %r = vector.insert %v, %a [%s] : !side into !sides
    affine.yield %r : !sides
  }
  %v = vector.shape_cast %t : !sides to !vec
  return %v : !vec
}

// storeside writes the data vector of one side of the blocks at p.
func.func private @storeside(%p: !p, %side: index, %v: !vec) {
  %t = vector.shape_cast %v : !vec to !sides
  affine.for %s = 0 to #S() {
    %q = func.call @sideat(%p, %side, %s) : (!p, index, index) -> !p
    %h = vector.extract %t[%s] : !side from !sides
    ptr.store %h, %q alignment = 1 : !side, !p
  }
  return
}

// sideat returns the address of a side of block s of the blocks that begin at p.
func.func private @sideat(%p: !p, %side: index, %s: index) -> !p {
  %c2 = arith.constant 2 : index
  %cGap = arith.constant #gap
  %b = arith.muli %s, %c2 : index
  %k = arith.addi %b, %side : index
  %o = arith.muli %k, %cGap : index
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  return %q : !p
}

// loadpair returns the data vectors of both sides at p.
func.func private @loadpair(%p: !p) -> (!vec, !vec) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %l = func.call @loadside(%p, %c0) : (!p, index) -> !vec
  %h = func.call @loadside(%p, %c1) : (!p, index) -> !vec
  return %l, %h : !vec, !vec
}

// storepair writes the data vectors of both sides at p.
func.func private @storepair(%p: !p, %l: !vec, %h: !vec) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  func.call @storeside(%p, %c0, %l) : (!p, index, !vec) -> ()
  func.call @storeside(%p, %c1, %h) : (!p, index, !vec) -> ()
  return
}

// xorpair returns the XOR of two pairs of data vectors, which is the sum of the elements in both fields.
func.func private @xorpair(%al: !vec, %ah: !vec, %bl: !vec, %bh: !vec) -> (!vec, !vec) {
  %l = arith.xori %al, %bl : !vec
  %h = arith.xori %ah, %bh : !vec
  return %l, %h : !vec, !vec
}

// tables returns the #T tables of the constant at a, one per data vector.
//
// @table reads each of them with an invariant load, because a kernel writes shards only. LLVM therefore keeps
// the tables in registers through the block loop.
func.func private @tables(%a: !p) -> !coef {
  %none = arith.constant dense<0> : !coef
  %t = affine.for %k = 0 to #T() iter_args(%at = %none) -> !coef {
    %v = func.call @table(%a, %k) : (!p, index) -> !vec
    %r = vector.insert %v, %at [%k] : !vec into !coef
    affine.yield %r : !coef
  }
  return %t : !coef
}
