// The lookup of the targets where one intrinsic does it: vpshufb on x86 and tbl on NEON.

// lookup returns, for every byte of the index x, the byte of the table t at that index. vpshufb looks an index
// up in the 16 bytes of its own lane, and every lane of t holds the same 16 bytes.
func.func private @lookup(%t: !vec, %x: !vec) -> !vec {
  %r = llvm.call_intrinsic #lookup(%t, %x) : (!vec, !vec) -> !vec
  return %r : !vec
}
