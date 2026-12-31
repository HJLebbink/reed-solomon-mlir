// The parts of a Leopard constant on the targets with GFNI. A part multiplies from one byte of an element to
// another. That is linear over the bits, whatever basis the field writes its elements in, so a part is an 8x8 bit
// matrix.

// table returns part k of the constant at a in every 64-bit word of a vector.
func.func private @table(%a: !p, %k: index) -> !vec {
  %q = func.call @at8(%a, %k) : (!p, index) -> !p
  %x = ptr.load %q invariant alignment = 8 : !p -> i64
  %v = vector.broadcast %x : i64 to !words
  %r = vector.bitcast %v : !words to !vec
  return %r : !vec
}

// part multiplies every byte of d by part k of the constant.
func.func private @part(%d: !vec, %t: !coef, %k: index) -> !vec {
  %m = vector.extract %t[%k] : !vec from !coef
  %r = func.call @mul(%d, %m) : (!vec, !vec) -> !vec
  return %r : !vec
}
