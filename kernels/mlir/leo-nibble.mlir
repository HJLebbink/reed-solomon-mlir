// The parts of a Leopard constant on the targets without GFNI. A part multiplies from one byte of an element to
// another. It is the pair of tables of 16 products that @mul of nibble.mlir reads.

// table returns table k of the constant at a in every 16 bytes of a vector. The tables stand #tablestep bytes apart.
func.func private @table(%a: !p, %k: index) -> !vec {
  %cStep = arith.constant #tablestep
  %o = arith.muli %k, %cStep : index
  %q = func.call @at(%a, %o) : (!p, index) -> !p
  %n = ptr.load %q invariant alignment = 1 : !p -> vector<16 x i8>
  %t = vector.broadcast %n : vector<16 x i8> to !lanes
  %v = vector.shape_cast %t : !lanes to !vec
  return %v : !vec
}

// part multiplies every byte of d by part k of the constant.
func.func private @part(%d: !vec, %t: !coef, %k: index) -> !vec {
  %all = vector.shape_cast %t : !coef to !pairs
  %c = vector.extract %all[%k] : !pair from !pairs
  %r = func.call @mul(%d, %c) : (!vec, !pair) -> !vec
  return %r : !vec
}
