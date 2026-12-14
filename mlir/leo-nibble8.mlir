// The multiply of the Leopard body of the GF(2^8) families that multiply with nibble tables: the
// AVX2 family and the two NEON targets.
//
// A shard of a GF(2^8) codec holds one byte per element. The two data vectors one group of the body
// holds are therefore two runs of elements of the shard, and no element is split. One field element
// has the two nibble tables of the GF(2^8) multiply. Those two tables are the coefficient of the
// GF(2^8) kernels of the package, and @mul of the target file reads them as one pair. @mul looks
// both nibbles of every byte of a vector up in the pair of tables and joins the two lookups with an
// XOR.
//
// The table set of one constant of the family is those two tables. Entry 0 is the table of the low
// nibble, and entry 1 is the table of the high nibble. @coefset of the hooks of the target hands
// out each table in the form @mul reads it, so the table set is the pair @mul takes.

// mulpair multiplies each of the two vectors of one group of elements, %dLo and %dHi, by the two
// nibble tables of one constant and returns the product of each. Neither vector is the other half
// of a split element, as a split shard would give them. The two vectors are two runs of the
// elements of the shard.
func.func private @mulpair(%dLo: !vec, %dHi: !vec, %t: !coef) -> (!vec, !vec) {
  %pLo = func.call @mul(%dLo, %t) : (!vec, !coef) -> !vec
  %pHi = func.call @mul(%dHi, %t) : (!vec, !coef) -> !vec
  return %pLo, %pHi : !vec, !vec
}
