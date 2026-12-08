// The body of the kernels of the binary XOR of two buffers, written once for the two forms of the
// family.
//
// One form adds a buffer into the buffer of the same length that it is added to, which is what a
// codec does when it merges a difference into a shard: the two sources are the destination and the
// buffer beside it, and the destination is read where it is written. The other form writes the
// binary XOR of two sources into a third buffer, which is what a butterfly needs when the two inputs
// stand where neither output may be built: the destination is read nowhere.
//
// Both forms are two loads, one XOR and one store of a data vector, and the two sources of a form
// are the two buffers its loads reach. The destination of both forms is the first buffer of the
// call, which is the only one of the three that a call writes.
//
// The loops, from the outside in:
//
//   for each group of cG bytes:                     (scf.for, the count comes from n)
//     for u in 0..U:                                (affine.for, constant bound)
//       read the data vector of each source         (@loadv, of the target)
//       XOR the two
//       store the sum into the destination          (@storev, of the target)
//
// The hooks @loadv and @storev come from the file of the target, where one access is alignment 1, so
// a call reaches buffers that stand at any offset in a shard, and @at comes from common.mlir. Bytes
// from cG*(n/cG) on stay untouched, as the other families of this tool leave them, and the caller of
// a kernel finishes such a tail.
//
// The lower command writes the name, the widths and the knobs into this file, kernel by kernel: a
// line whose last comment is xor: and the name of a marker, as xor:cG, is one it rewrites, and the
// file is whole MLIR as it stands, holding the form that writes into a third buffer on the 256-bit
// target it is written against. The markers:
//
//   name              the name of the kernel function
//   vec               the type of one data vector
//   cG                the bytes one iteration of the block loop covers: U data vectors
//   cW                the bytes one data vector of the target holds
//   forU              the bound of the loop over the data vectors of a group
//   srcA, srcB        the source of the first load and of the second one, which is the destination
//                     itself for the form that adds a buffer into what it writes

!vec = vector<32 x i8> // xor:vec

func.func @xorAvx2_to_32_u1(%x: !p, %y: !p, %z: !p, %n: index) { // xor:name
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index

  // One iteration of the block loop covers G bytes of every buffer of the call, and one data vector
  // of the target holds W of them.
  %cG = arith.constant 32 : index // xor:cG
  %cW = arith.constant 32 : index // xor:cW

  %groups = arith.divui %n, %cG : index
  scf.for %b = %c0 to %groups step %c1 {
    %g = arith.muli %b, %cG : index
    affine.for %u = 0 to 1 { // xor:forU
      %uo = arith.muli %u, %cW : index
      %o = arith.addi %g, %uo : index
      %va = func.call @loadv(%y, %o) : (!p, index) -> !vec // xor:srcA
      %vb = func.call @loadv(%z, %o) : (!p, index) -> !vec // xor:srcB
      %s = arith.xori %va, %vb : !vec
      func.call @storev(%x, %o, %s) : (!p, index, !vec) -> ()
    }
  }
  func.return
}
