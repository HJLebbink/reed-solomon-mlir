// The tables of a Leopard constant on the targets without GFNI: tables of 16 products, one per four bits.

// table returns table k of the constant at a in every 16 bytes of a vector.
func.func private @table(%a: !p, %k: index) -> !vec {
  %c16 = arith.constant 16 : index
  %o = arith.muli %k, %c16 : index
  %q = func.call @at(%a, %o) : (!p, index) -> !p
  %n = ptr.load %q invariant alignment = 1 : !p -> vector<16 x i8>
  %t = vector.broadcast %n : vector<16 x i8> to !lanes
  %v = vector.shape_cast %t : !lanes to !vec
  return %v : !vec
}
