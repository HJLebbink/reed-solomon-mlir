// What every Leopard kernel shares: the access to a shard and the tables of a constant.
//
// A kernel codes one !unit at a time, which is 64 bytes of a shard. LLVM cuts the reads, the writes and the sums
// of units into the data vectors of the target. Only @mulunit names the data vectors, as the rows of a !rows.
//
// - A shard of a GF(2^16) codec holds its elements split. Bytes 0 to 31 of a unit are the low bytes of 32
//   elements, and bytes 32 to 63 are the high bytes of the same elements.
// - A shard of a GF(2^8) codec holds one byte per element.

// load returns the unit at p + o.
func.func private @load(%p: !p, %o: index) -> !unit {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  %u = ptr.load %q alignment = 1 : !p -> !unit
  return %u : !unit
}

// store writes the unit u at p + o. With #add, it adds u to the bytes there.
func.func private @store(%p: !p, %o: index, %u: !unit) {
  %add = arith.constant #add
  %old = func.call @load(%p, %o) : (!p, index) -> !unit
  %keep = func.call @when(%old, %add) : (!unit, i1) -> !unit
  %sum = arith.xori %u, %keep : !unit
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  ptr.store %sum, %q alignment = 1 : !unit, !p
  return
}

// when returns u, or zeros when on is false. Every kernel fixes on, so LLVM drops the work behind zeros.
func.func private @when(%u: !unit, %on: i1) -> !unit {
  %zeros = arith.constant dense<0> : !unit
  %r = arith.select %on, %u, %zeros : !unit
  return %r : !unit
}

// tables returns the #T tables of constant c in the array a, one per data vector.
//
// @table reads each of them with an invariant load, because a kernel writes shards only. LLVM therefore keeps
// the tables in registers through the loops.
func.func private @tables(%a: !p, %c: index) -> !coef {
  %cWords = arith.constant #words
  %w = arith.muli %c, %cWords : index
  %q = func.call @at8(%a, %w) : (!p, index) -> !p
  %none = arith.constant dense<0> : !coef
  %t = affine.for %k = 0 to #T() iter_args(%at = %none) -> !coef {
    %v = func.call @table(%q, %k) : (!p, index) -> !vec
    %r = vector.insert %v, %at [%k] : !vec into !coef
    affine.yield %r : !coef
  }
  return %t : !coef
}
