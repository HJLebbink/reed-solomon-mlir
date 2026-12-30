// The tables of a Leopard constant on the targets with GFNI: the 8x8 bit matrices of its multiply.

// table returns matrix k of the constant at a in every 64-bit word of a vector.
func.func private @table(%a: !p, %k: index) -> !vec {
  %q = func.call @at8(%a, %k) : (!p, index) -> !p
  %x = ptr.load %q invariant alignment = 8 : !p -> i64
  %v = vector.broadcast %x : i64 to !words
  %r = vector.bitcast %v : !words to !vec
  return %r : !vec
}
