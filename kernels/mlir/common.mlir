// The pointer type and the address helpers of every kernel.
//
// A kernel is a run of files. The generator writes the values of the kernel in front of them as aliases, such
// as `!vec = vector<64 x i8>`, `#width = 64 : index` and `#I = affine_map<() -> (12)>`. A file reads an alias
// as a type, as `arith.constant #width` or as the bound `0 to #I()` of a loop. No file is edited per kernel.
// docs/lowering.md lists the files and the aliases.

!p = !ptr.ptr<#llvm.address_space<0>>

// at returns p + o.
func.func private @at(%p: !p, %o: index) -> !p {
  %i = arith.index_cast %o : index to i64
  %r = ptr.ptr_add %p, %i : !p, i64
  return %r : !p
}

// at8 returns the address of 64-bit word i at p.
func.func private @at8(%p: !p, %i: index) -> !p {
  %c8 = arith.constant 8 : index
  %o = arith.muli %i, %c8 : index
  %r = func.call @at(%p, %o) : (!p, index) -> !p
  return %r : !p
}

// slice returns the data pointer of slice k of the array h of Go slice headers. A header is 24 bytes: the
// data pointer, the length and the capacity.
//
// The load is invariant, because no kernel writes a header. LLVM may therefore keep the pointer in a register
// through the loops.
func.func private @slice(%h: !p, %k: index) -> !p {
  %c3 = arith.constant 3 : index
  %w = arith.muli %k, %c3 : index
  %q = func.call @at8(%h, %w) : (!p, index) -> !p
  %r = ptr.load %q invariant alignment = 8 : !p -> !p
  return %r : !p
}
