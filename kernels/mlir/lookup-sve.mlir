// The lookup of the 256-bit SVE target.
//
// Every vector of the kernels has a fixed length of 32 bytes. The flags of `opt` and `llc` say that an SVE
// register holds exactly 256 bits, so such a vector fills one register. A kernel codes wrong bytes on a CPU
// whose registers have another length, and the gate of its dispatch table asks the CPU for that length.

// lookup returns, for every byte of the index x, the byte of the table t at that index. The intrinsic takes
// scalable vectors. The moves between the two kinds of vector cost no instruction at 256 bits.
func.func private @lookup(%t: !vec, %x: !vec) -> !vec {
  %none = arith.constant dense<0> : vector<[16]xi8>
  %st = vector.scalable.insert %t, %none[0] : !vec into vector<[16]xi8>
  %sx = vector.scalable.insert %x, %none[0] : !vec into vector<[16]xi8>
  %sr = llvm.call_intrinsic "llvm.aarch64.sve.tbl.nxv16i8"(%st, %sx)
     : (vector<[16]xi8>, vector<[16]xi8>) -> vector<[16]xi8>
  %r = vector.scalable.extract %sr[0] : !vec from vector<[16]xi8>
  return %r : !vec
}
