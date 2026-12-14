// The NEON hooks of the Leopard body that both NEON targets and both of their fields share.
//
// The lower command builds a kernel from six files. The order is common.mlir, the file of the
// target, the body, leo-shard.mlir, this file, and the multiply of the field. @loadv and @storev of
// the block loop therefore come from the file of the target. leo-shard.mlir holds the reads and the
// writes of the sides of the blocks of a shard. This file adds the entry of the table set of one
// constant and the type of the pair of tables @mul of the target file reads. The multiply of the
// pair of vectors one group of elements forms is the one hook the two fields do not share, so
// leo-nibble16.mlir and leo-nibble8.mlir each hold one. The AVX2 target shares those two files. The
// hooks name the vector types that the body defines, so the lower command reads the hooks after the
// body.

// pair is the coefficient of @mul of the target file: the two nibble tables of one byte.
!pair = vector<2 x 16 x i8>

// coefset returns entry %k of the table set of the constant at %a: one 16-byte nibble table. That
// table is one data vector of this target and needs no spread. The load is an invariant one,
// because the kernel reads the tables and writes only the shards. The tables therefore stay in
// registers through the block loop.
func.func private @coefset(%a: !p, %k: index) -> !vec {
  %c16 = arith.constant 16 : index
  %o = arith.muli %k, %c16 : index
  %q = func.call @at(%a, %o) : (!p, index) -> !p
  %x = ptr.load %q invariant alignment = 1 : !p -> !vec
  return %x : !vec
}
