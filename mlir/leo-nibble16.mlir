// The multiply of the Leopard body of the GF(2^16) families that multiply with nibble tables: the
// AVX2 family and the two NEON targets.
//
// A multiply over GF(2^16) by a fixed constant is linear over the bits of the element. On a core
// with no affine transform, one byte of a product therefore needs a pair of nibble tables. The low
// nibble of a byte reaches its table by one table lookup (vpshufb or tbl), and the high nibble
// reaches its table by another. An XOR joins the two halves of the byte.
//
// One field element therefore has eight tables. Four of them write the low byte of a product of an
// element, and four of them write the high byte of that product. The two nibbles of one byte of the
// element give one pair of tables for the low byte of a product and one pair for its high byte.
//
// Entry k of the table set is the table of nibble k&3 of the element that writes the byte of the
// product at k>>2. The four entries at the head of the set are the four nibbles of the element as
// the low byte of a product reads them. The four above them are the same nibbles as the high byte
// of a product reads them.
//
// Nibble 0 and 1 of the element are the two nibbles of its low byte, and nibble 2 and 3 are those
// of its high byte. The data vector of side 0 reads the tables of nibble 0 and 1, and the data
// vector of side 1 reads the tables of nibble 2 and 3.
//
// @mul of the target file looks both nibbles of every byte of a vector up in the pair of tables of
// one position. The pair of tables of one position multiplies one nibble of every element of the
// group. The XOR of the two calls that write one byte of the product is the field sum of the two
// nibbles of that byte. The hooks of the target define !pair, the type of that pair of tables, and
// @coefset of those hooks hands out each table in the form @mul reads it.

// mulpair multiplies the split vectors of one group of elements (%dLo, %dHi) by the eight nibble
// tables of one constant. mulpair returns the low bytes and the high bytes of the products.
func.func private @mulpair(%dLo: !vec, %dHi: !vec, %t: !coef) -> (!vec, !vec) {
  %zero = arith.constant dense<0> : !pair
  %t0 = vector.extract %t[0] : !vec from !coef
  %t1 = vector.extract %t[1] : !vec from !coef
  %t2 = vector.extract %t[2] : !vec from !coef
  %t3 = vector.extract %t[3] : !vec from !coef
  %t4 = vector.extract %t[4] : !vec from !coef
  %t5 = vector.extract %t[5] : !vec from !coef
  %t6 = vector.extract %t[6] : !vec from !coef
  %t7 = vector.extract %t[7] : !vec from !coef

  // %nNp is the pair of two tables that @mul reads as one coefficient. The pair holds the two
  // nibble tables that write one byte of the product from the two nibbles of one byte of an
  // element. %n0p and %n2p belong to the low byte of the element, and %n1p and %n3p belong to its
  // high byte.
  %n0 = vector.insert %t0, %zero [0] : !vec into !pair
  %n0p = vector.insert %t1, %n0 [1] : !vec into !pair
  %n1 = vector.insert %t2, %zero [0] : !vec into !pair
  %n1p = vector.insert %t3, %n1 [1] : !vec into !pair
  %n2 = vector.insert %t4, %zero [0] : !vec into !pair
  %n2p = vector.insert %t5, %n2 [1] : !vec into !pair
  %n3 = vector.insert %t6, %zero [0] : !vec into !pair
  %n3p = vector.insert %t7, %n3 [1] : !vec into !pair

  %lo0 = func.call @mul(%dLo, %n0p) : (!vec, !pair) -> !vec
  %lo1 = func.call @mul(%dHi, %n1p) : (!vec, !pair) -> !vec
  %hi0 = func.call @mul(%dLo, %n2p) : (!vec, !pair) -> !vec
  %hi1 = func.call @mul(%dHi, %n3p) : (!vec, !pair) -> !vec

  %pLo = arith.xori %lo0, %lo1 : !vec
  %pHi = arith.xori %hi0, %hi1 : !vec
  return %pLo, %pHi : !vec, !vec
}
