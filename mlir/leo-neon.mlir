// The NEON hooks of the Leopard body that both NEON targets and both of their fields share.
//
// The lower command builds a kernel from common.mlir, the file of its target, the body,
// leo-shard.mlir, this file and the multiply of its field, in that order. @loadv and @storev of the
// block loop therefore come from the file of the target, and leo-shard.mlir holds the reads and the
// writes of the sides of the blocks of a shard. This file adds the entry of the table set of one
// constant and the type of the pair of tables @mul of the target file reads. The multiply of the
// pair of vectors one group of elements forms is the one hook the two fields do not share, so
// leo-nibble16.mlir and leo-nibble8.mlir each hold one, which the AVX2 target shares. The hooks name
// the vector types the body defines, which is why they are read after it.

// pair is the coefficient of @mul of the target file: the two nibble tables of one byte.
!pair = vector<2 x 16 x i8>

// coefset returns entry %k of the table set of the constant at %a: one 16-byte nibble table, which
// is one data vector of this target and needs no spread. The load is an invariant one, because the
// kernel reads the tables and writes only the shards, so they stay in registers through the block
// loop.
func.func private @coefset(%a: !p, %k: index) -> !vec {
  %c16 = arith.constant 16 : index
  %o = arith.muli %k, %c16 : index
  %q = func.call @at(%a, %o) : (!p, index) -> !p
  %x = ptr.load %q invariant alignment = 1 : !p -> !vec
  return %x : !vec
}
