// The multiply of the Leopard body of the GF(2^8) families that multiply with nibble tables: the
// AVX2 family and the two NEON targets.
//
// A shard of a GF(2^8) codec holds one byte per element, so the two data vectors one group of the
// body holds are two runs of elements of the shard and no split of one element. One field element
// has the two nibble tables of the GF(2^8) multiply, which is the coefficient of the GF(2^8) kernels
// of the package and the pair @mul of the target file reads: it looks both nibbles of every byte of
// a vector up in the pair of tables and joins the two lookups with an XOR.
//
// The table set of one constant of the family is those two tables, entry 0 the table of the low
// nibble and entry 1 that of the high one. @coefset of the hooks of the target hands out each table
// in the form @mul reads it, so the table set is the pair @mul takes.

// mulpair multiplies each of the two vectors of one group of elements, %dLo and %dHi, by the two
// nibble tables of one constant and returns the product of each. Neither of the two is the other's
// other half, as a split shard would make them: they are two runs of the elements of the shard.
func.func private @mulpair(%dLo: !vec, %dHi: !vec, %t: !coef) -> (!vec, !vec) {
  %pLo = func.call @mul(%dLo, %t) : (!vec, !coef) -> !vec
  %pHi = func.call @mul(%dHi, %t) : (!vec, !coef) -> !vec
  return %pLo, %pHi : !vec, !vec
}
