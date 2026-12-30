// The multiply of the targets without GFNI. A coefficient is a pair of tables of 16 products: one table for the
// low four bits of a byte and one for the high four bits. Two lookups and an XOR multiply every byte of a data
// vector. @lookup is the lookup of the target.

// coef returns the two tables of coefficient w. The tables of input j and output i are block j*O+i of a, as
// gf256Argument fills the array. The low table fills the first half of a block and the high table the second
// half. Each half repeats the 16 bytes of its table, so one load fills a register with them.
//
// The loads are not invariant. As far as LLVM knows, a store to an output may change a table, so a load inside
// the block loop stays inside the loop.
func.func private @coef(%a: !p, %w: index) -> !pair {
  %cBlock = arith.constant #block
  %cHalf = arith.constant #half
  %o0 = arith.muli %w, %cBlock : index
  %o1 = arith.addi %o0, %cHalf : index
  %q0 = func.call @at(%a, %o0) : (!p, index) -> !p
  %q1 = func.call @at(%a, %o1) : (!p, index) -> !p
  %lo = ptr.load %q0 alignment = 1 : !p -> !vec
  %hi = ptr.load %q1 alignment = 1 : !p -> !vec
  %none = arith.constant dense<0> : !pair
  %t0 = vector.insert %lo, %none [0] : !vec into !pair
  %t1 = vector.insert %hi, %t0 [1] : !vec into !pair
  return %t1 : !pair
}

// mul multiplies every byte of d by the coefficient whose tables c holds. The split of d is the same for every
// output of an input, so LLVM computes it once.
//
// Bit 7 of an index of vpshufb must be clear, because a set bit writes a zero byte. The mask clears it for the
// low nibble, and the logical shift clears it for the high one.
func.func private @mul(%d: !vec, %c: !pair) -> !vec {
  %lo = vector.extract %c[0] : !vec from !pair
  %hi = vector.extract %c[1] : !vec from !pair
  %c4 = arith.constant dense<4> : !vec
  %c15 = arith.constant dense<15> : !vec
  %high = arith.shrui %d, %c4 : !vec
  %low = arith.andi %d, %c15 : !vec
  %tl = func.call @lookup(%lo, %low) : (!vec, !vec) -> !vec
  %th = func.call @lookup(%hi, %high) : (!vec, !vec) -> !vec
  %r = arith.xori %tl, %th : !vec
  return %r : !vec
}

// mul2 multiplies every byte of d by 2, the only multiply of a coefficient-bit kernel on these targets. A byte
// plus itself is the product without its ninth bit. A byte whose top bit was set takes the XOR with 0x1D, the
// low byte of the polynomial 0x11D. The arithmetic shift turns that top bit into a byte of ones or zeros.
func.func private @mul2(%d: !vec) -> !vec {
  %c7 = arith.constant dense<7> : !vec
  %c29 = arith.constant dense<29> : !vec
  %top = arith.shrsi %d, %c7 : !vec
  %red = arith.andi %top, %c29 : !vec
  %dbl = arith.addi %d, %d : !vec
  %r = arith.xori %dbl, %red : !vec
  return %r : !vec
}
