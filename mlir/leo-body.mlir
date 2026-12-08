// The body of the Leopard kernels of two shards, written once for the four forms of the family.
//
// A Leopard codec runs a radix-4 FFT over GF(2^16), and the butterfly of that FFT needs the two-way
// butterfly and the multiply by one field constant. A shard holds its elements split rather than
// interleaved: in a block of 64 bytes the bytes at 0 to 31 are the low bytes of 32 elements and the
// bytes at 32 to 63 are the high bytes of those same elements. One data vector therefore holds the
// low bytes or the high bytes of W elements, and the multiply of one element reads the four nibbles
// of both of its bytes, so the hooks of a target take and give the pair of vectors together.
//
// With the XOR of the field standing for both sums, the butterfly of the shards x and y with the
// constant c turns the pair (x, y) into (x + c*y, x + (c+1)*y). The four forms the body writes, with
// the value each one multiplies and the value each one gives y:
//
//   fftDIT2      multiplies the y that was read,    x = x + c*y,     y takes the new x above the old
//   ifftDIT2     multiplies x + y,                  x = x + c*(x+y), y takes x + y of the old pair
//   mulgf16Xor   multiplies the y that was read,    x = x + c*y,     no second shard
//   mulgf16      multiplies the y that was read,    x = c*y,         no second shard
//
// The store of the new x before the value of y is settled is what makes these a butterfly: at the
// forward form y takes the new x, so it holds the product too.
//
// The file holds the butterfly of two buffers and the butterfly of four buffers, which together make
// up the family. The four-buffer butterfly and its knobs are written down above its own function.
//
// The loops, from the outside in:
//
//   for each group of cG bytes:                     (scf.for, the count comes from n)
//     for u in 0..U:                                (affine.for, constant bound)
//       read the low and the high vector of x and of y of block u
//       multiply one of them by the constant        (@mulpair, of the pair)
//       store the new x, and the new y where there is one
//
// The table set of the constant is read once, before the block loop, by @coefset. The kernel writes
// the shards and reads nothing but them and that table, which is why the load of a table is an
// invariant one and its four vectors stay in registers through the loop.
//
// The lower command writes the name, the widths and the knobs into this file, kernel by kernel: a
// line whose last comment is leo: and the name of a marker, as leo:cB, is one it rewrites, and the
// file is whole MLIR as it stands, holding the form of fftDIT2 on the 256-bit GFNI target it is
// written against. The markers:
//
//   name, name4     the name of the kernel function of the two-buffer butterfly and of the
//                   four-buffer one: the lower command gives the function whose knob does not name
//                   the kernel a name no caller reaches, and the one it does this kernel's name
//   vec, coef         the type of one data vector and of the table set of one coefficient
//   cB                the bytes one iteration of the U loop covers in each shard: the two sides of
//                     the elements one pair of data vectors holds, which is one block of a shard for
//                     a target the width of one side and two blocks for one twice as wide
//   cG                the bytes one iteration of the block loop covers: U blocks
//   cC2, cC3          the 64-bit words before the second and the third constant inside the argument
//                     the four-buffer butterfly reads
//   cX                the X knob: 0 is the forward butterfly of fftDIT2, 1 the inverse butterfly of
//                     ifftDIT2, 2 no butterfly at all, which is what the two multiply forms are. The
//                     four-buffer function takes 0 or 1, for its two forms.
//   cA                the A knob: 1 writes the product above the bytes x holds, 0 writes it alone
//   m1, m2, m3        the mask knobs of the four-buffer butterfly: 0 multiplies with the constant of
//                     the slot and 1 leaves the multiply of that constant out
//   forT, forU        the bound of a constant loop, of the table set and of the blocks of a group
//   blocks            the count of iterations: the bytes of the call divided by the bytes of one
//                     iteration

!vec = vector<32 x i8> // leo:vec
!coef = vector<4 x 32 x i8> // leo:coef

func.func @leoGFNI256_fftDIT2_32_u1(%x: !p, %y: !p, %table: !p, %n: index) { // leo:name
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index

  // One block of a shard holds the low bytes and the high bytes of the elements of the block, one
  // data vector of the target holds one side of as many of those blocks as it is wide, and one
  // iteration of the block loop holds U data vectors of each shard.
  %cB = arith.constant 64 : index // leo:cB
  %cG = arith.constant 64 : index // leo:cG

  // The X knob. At 0 the multiply takes the y that was read and y takes the new x above the old y.
  // At 1 the multiply takes x XOR y, which is the value y takes. At 2 there is no second shard: the
  // multiply takes the y that was read and only x is written.
  %cX = arith.constant 0 : index // leo:cX

  // The A knob. At 1 the product goes above the bytes x already holds. At 0 the product is written
  // alone, and the reads of x reach nothing.
  %cA = arith.constant 1 : index // leo:cA

  // The three conditions the knobs decide. Every one of them is constant, so every arith.select
  // below folds and the arm it leaves out goes with its operations.
  %butterfly = arith.cmpi slt, %cX, %c2 : index
  %forward = arith.cmpi eq, %cX, %c0 : index
  %inverse = arith.cmpi eq, %cX, %c1 : index
  %keepX = arith.cmpi ne, %cA, %c0 : index

  %zeroVec = arith.constant dense<0> : !vec
  %zeroTabs = arith.constant dense<0> : !coef

  // The table set of the one constant of the call, read before the block loop. @coefset of the hooks
  // of the target says what entry k of it is: the affine transform of one 64-bit matrix word, or one
  // 16-byte nibble table spread over both halves of the data-vector register.
  %tabs = affine.for %k = 0 to 4 iter_args(%at = %zeroTabs) -> !coef { // leo:forT
    %t = func.call @coefset(%table, %k) : (!p, index) -> !vec
    %r = vector.insert %t, %at [%k] : !vec into !coef
    affine.yield %r : !coef
  }

  %groups = arith.divui %n, %cG : index // leo:blocks
  scf.for %b = %c0 to %groups step %c1 {
    %g = arith.muli %b, %cG : index
    affine.for %u = 0 to 1 { // leo:forU
      %ub = arith.muli %u, %cB : index
      %o = arith.addi %g, %ub : index
      %px = func.call @at(%x, %o) : (!p, index) -> !p
      %py = func.call @at(%y, %o) : (!p, index) -> !p

      // The two vectors of x and the two of y that this block holds. @shardload of the hooks puts a
      // data vector together of the side of each block it spans, which is what the split layout of
      // the shard asks for: the low bytes of the elements of a block and their high bytes stand 32
      // bytes apart, and a vector wider than that holds the sides of two blocks.
      %xLo = func.call @shardload(%px, %c0) : (!p, index) -> !vec
      %xHi = func.call @shardload(%px, %c1) : (!p, index) -> !vec
      %yLo = func.call @shardload(%py, %c0) : (!p, index) -> !vec
      %yHi = func.call @shardload(%py, %c1) : (!p, index) -> !vec

      // The sum the inverse butterfly multiplies and the value it gives y.
      %sumLo = arith.xori %xLo, %yLo : !vec
      %sumHi = arith.xori %xHi, %yHi : !vec

      // The operand of the multiply: the sum at the inverse butterfly, the y that was read at
      // every other form.
      %mLo = arith.select %inverse, %sumLo, %yLo : !vec
      %mHi = arith.select %inverse, %sumHi, %yHi : !vec
      %pLo, %pHi = func.call @mulpair(%mLo, %mHi, %tabs) : (!vec, !vec, !coef) -> (!vec, !vec)

      // The new x: the product, with the bytes x held above it where the A knob is on. Where it is
      // off, the read of x above reaches nothing and goes.
      %intoLo = arith.select %keepX, %xLo, %zeroVec : !vec
      %intoHi = arith.select %keepX, %xHi, %zeroVec : !vec
      %newXLo = arith.xori %pLo, %intoLo : !vec
      %newXHi = arith.xori %pHi, %intoHi : !vec
      func.call @shardstore(%px, %c0, %newXLo) : (!p, index, !vec) -> ()
      func.call @shardstore(%px, %c1, %newXHi) : (!p, index, !vec) -> ()

      // The new y: the sum at the inverse butterfly, and the new x with the old y above it at the
      // forward one. Where the X knob says the kernel has no second shard, the value of y is the new
      // x and its address is the address of x, so the store below writes bytes the store above
      // already wrote and no store of the pair survives.
      %upLo = arith.select %forward, %yLo, %zeroVec : !vec
      %upHi = arith.select %forward, %yHi, %zeroVec : !vec
      %newYLo = arith.xori %newXLo, %upLo : !vec
      %newYHi = arith.xori %newXHi, %upHi : !vec
      %storeYLo = arith.select %inverse, %sumLo, %newYLo : !vec
      %storeYHi = arith.select %inverse, %sumHi, %newYHi : !vec
      %qy = arith.select %butterfly, %py, %px : !p
      func.call @shardstore(%qy, %c0, %storeYLo) : (!p, index, !vec) -> ()
      func.call @shardstore(%qy, %c1, %storeYHi) : (!p, index, !vec) -> ()
    }
  }
  func.return
}

// The radix-4 butterfly of the same codec: the layer of stride d and the layer of stride twice d of
// one group of four buffers, in one pass over those four buffers.
//
// The transform of leopard16_fft.go runs the two layers as four butterflies of two buffers each, and
// every one of them reads its two buffers and writes them back. This kernel reads the four buffers
// once and writes them once, which leaves the pair of layers one read and one write of a buffer
// instead of two of each. The three field constants of the group are the constants the four
// butterflies use: c1 of the pair above the pair below at the stride of d, c3 of the second pair at
// the same stride, and c2 of both pairs at the stride of twice d. The constant c2 therefore reaches
// two multiplies.
//
// The caller hands the four buffers as the slice headers of a Go [][]byte, which @slice reads, and
// the count of bytes of each that the call covers as n. The kernel writes whole blocks and leaves
// the bytes of a block count that is not whole to the caller, as the radix-2 forms do. consts holds
// the blocks of the three constants laid end to end, the block of c1 first, that of c2 above it and
// that of c3 above that, each of them as @coefset of the target hands it out.
//
// The three mask knobs say which of the three constants the kernel multiplies with. A skew entry of
// the zero element leaves its multiply out of the butterfly, because the product of the zero element
// adds nothing, and the kernel of that case reads no table for that constant. The two butterflies of
// the stride of twice d share the second constant, so one mask covers both of their multiplies.
//
// With the X knob at 1 the kernel runs the inverse butterfly of ifftDIT4, which multiplies the sum of
// the pair and gives that sum to the lower buffer of each pair, and at 0 the forward butterfly of
// fftDIT4, which multiplies the buffer that was read and gives the new value of the upper buffer to
// the lower one. Every condition below is constant, so the path the knob does not choose goes with
// its operations and the kernel holds one butterfly.
func.func @leoGFNI256_ifftDIT4_32_u1(%shards: !p, %consts: !p, %n: index) { // leo:name4
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index

  // One iteration of the block loop covers the same count of bytes of each buffer as the radix-2
  // body does, so the two kernels of a family leave the same tail to the caller.
  %cB = arith.constant 64 : index // leo:cB
  %cG = arith.constant 64 : index // leo:cG

  // The 64-bit words one constant takes inside consts.
  %cC2 = arith.constant 8 : index // leo:cC2
  %cC3 = arith.constant 16 : index // leo:cC3

  // The X knob: 1 for the inverse butterfly, 0 for the forward one.
  %cX = arith.constant 1 : index // leo:cX
  %inverse = arith.cmpi eq, %cX, %c1 : index

  // The three mask knobs: 0 multiplies with the constant, 1 leaves its multiply out.
  %cM1 = arith.constant 0 : index // leo:m1
  %cM2 = arith.constant 0 : index // leo:m2
  %cM3 = arith.constant 0 : index // leo:m3
  %use1 = arith.cmpi eq, %cM1, %c0 : index
  %use2 = arith.cmpi eq, %cM2, %c0 : index
  %use3 = arith.cmpi eq, %cM3, %c0 : index

  %zeroVec = arith.constant dense<0> : !vec
  %zeroTabs = arith.constant dense<0> : !coef

  // The table set of each of the three constants, read before the block loop.
  %tabs1 = affine.for %k = 0 to 4 iter_args(%at = %zeroTabs) -> !coef { // leo:forT
    %t = func.call @coefset(%consts, %k) : (!p, index) -> !vec
    %r = vector.insert %t, %at [%k] : !vec into !coef
    affine.yield %r : !coef
  }
  %pb = func.call @at8(%consts, %cC2) : (!p, index) -> !p
  %tabs2 = affine.for %k = 0 to 4 iter_args(%at = %zeroTabs) -> !coef { // leo:forT
    %t = func.call @coefset(%pb, %k) : (!p, index) -> !vec
    %r = vector.insert %t, %at [%k] : !vec into !coef
    affine.yield %r : !coef
  }
  %pc = func.call @at8(%consts, %cC3) : (!p, index) -> !p
  %tabs3 = affine.for %k = 0 to 4 iter_args(%at = %zeroTabs) -> !coef { // leo:forT
    %t = func.call @coefset(%pc, %k) : (!p, index) -> !vec
    %r = vector.insert %t, %at [%k] : !vec into !coef
    affine.yield %r : !coef
  }

  // The four buffers of the group, read out of the slice headers the caller filled.
  %p0 = func.call @slice(%shards, %c0) : (!p, index) -> !p
  %p1 = func.call @slice(%shards, %c1) : (!p, index) -> !p
  %p2 = func.call @slice(%shards, %c2) : (!p, index) -> !p
  %p3 = func.call @slice(%shards, %c3) : (!p, index) -> !p

  %groups = arith.divui %n, %cG : index // leo:blocks
  scf.for %b = %c0 to %groups step %c1 {
    %g = arith.muli %b, %cG : index
    affine.for %u = 0 to 1 { // leo:forU
      %ub = arith.muli %u, %cB : index
      %o = arith.addi %g, %ub : index
      %a0 = func.call @at(%p0, %o) : (!p, index) -> !p
      %a1 = func.call @at(%p1, %o) : (!p, index) -> !p
      %a2 = func.call @at(%p2, %o) : (!p, index) -> !p
      %a3 = func.call @at(%p3, %o) : (!p, index) -> !p

      // The two sides of the block of each of the four buffers.
      %r0l = func.call @shardload(%a0, %c0) : (!p, index) -> !vec
      %r0h = func.call @shardload(%a0, %c1) : (!p, index) -> !vec
      %r1l = func.call @shardload(%a1, %c0) : (!p, index) -> !vec
      %r1h = func.call @shardload(%a1, %c1) : (!p, index) -> !vec
      %r2l = func.call @shardload(%a2, %c0) : (!p, index) -> !vec
      %r2h = func.call @shardload(%a2, %c1) : (!p, index) -> !vec
      %r3l = func.call @shardload(%a3, %c0) : (!p, index) -> !vec
      %r3h = func.call @shardload(%a3, %c1) : (!p, index) -> !vec

      // The inverse butterfly: the sum of each pair, the sum of the two upper results and the sum
      // of the two lower ones, and the three multiplies the two layers run.
      %i01l = arith.xori %r0l, %r1l : !vec
      %i01h = arith.xori %r0h, %r1h : !vec
      %i23l = arith.xori %r2l, %r3l : !vec
      %i23h = arith.xori %r2h, %r3h : !vec
      %im1l, %im1h = func.call @mulpair(%i01l, %i01h, %tabs1) : (!vec, !vec, !coef) -> (!vec, !vec)
      %im1sl = arith.select %use1, %im1l, %zeroVec : !vec
      %im1sh = arith.select %use1, %im1h, %zeroVec : !vec
      %iA1l = arith.xori %r0l, %im1sl : !vec
      %iA1h = arith.xori %r0h, %im1sh : !vec
      %im3l, %im3h = func.call @mulpair(%i23l, %i23h, %tabs3) : (!vec, !vec, !coef) -> (!vec, !vec)
      %im3sl = arith.select %use3, %im3l, %zeroVec : !vec
      %im3sh = arith.select %use3, %im3h, %zeroVec : !vec
      %iC1l = arith.xori %r2l, %im3sl : !vec
      %iC1h = arith.xori %r2h, %im3sh : !vec
      %iACl = arith.xori %iA1l, %iC1l : !vec
      %iACh = arith.xori %iA1h, %iC1h : !vec
      %iBDl = arith.xori %i01l, %i23l : !vec
      %iBDh = arith.xori %i01h, %i23h : !vec
      %im2l, %im2h = func.call @mulpair(%iACl, %iACh, %tabs2) : (!vec, !vec, !coef) -> (!vec, !vec)
      %im2sl = arith.select %use2, %im2l, %zeroVec : !vec
      %im2sh = arith.select %use2, %im2h, %zeroVec : !vec
      %im2tl, %im2th = func.call @mulpair(%iBDl, %iBDh, %tabs2) : (!vec, !vec, !coef) -> (!vec, !vec)
      %im2ul = arith.select %use2, %im2tl, %zeroVec : !vec
      %im2uh = arith.select %use2, %im2th, %zeroVec : !vec
      %iO0l = arith.xori %iA1l, %im2sl : !vec
      %iO0h = arith.xori %iA1h, %im2sh : !vec
      %iO1l = arith.xori %i01l, %im2ul : !vec
      %iO1h = arith.xori %i01h, %im2uh : !vec

      // The forward butterfly: the two products of the second constant, the two results of the
      // first layer, and the products of the first and the third constant above them.
      %fm2al, %fm2ah = func.call @mulpair(%r2l, %r2h, %tabs2) : (!vec, !vec, !coef) -> (!vec, !vec)
      %fm2asl = arith.select %use2, %fm2al, %zeroVec : !vec
      %fm2ash = arith.select %use2, %fm2ah, %zeroVec : !vec
      %fA1l = arith.xori %r0l, %fm2asl : !vec
      %fA1h = arith.xori %r0h, %fm2ash : !vec
      %fC1l = arith.xori %r2l, %fA1l : !vec
      %fC1h = arith.xori %r2h, %fA1h : !vec
      %fm2bl, %fm2bh = func.call @mulpair(%r3l, %r3h, %tabs2) : (!vec, !vec, !coef) -> (!vec, !vec)
      %fm2bsl = arith.select %use2, %fm2bl, %zeroVec : !vec
      %fm2bsh = arith.select %use2, %fm2bh, %zeroVec : !vec
      %fB1l = arith.xori %r1l, %fm2bsl : !vec
      %fB1h = arith.xori %r1h, %fm2bsh : !vec
      %fD1l = arith.xori %r3l, %fB1l : !vec
      %fD1h = arith.xori %r3h, %fB1h : !vec
      %fm1l, %fm1h = func.call @mulpair(%fB1l, %fB1h, %tabs1) : (!vec, !vec, !coef) -> (!vec, !vec)
      %fm1sl = arith.select %use1, %fm1l, %zeroVec : !vec
      %fm1sh = arith.select %use1, %fm1h, %zeroVec : !vec
      %fm3l, %fm3h = func.call @mulpair(%fD1l, %fD1h, %tabs3) : (!vec, !vec, !coef) -> (!vec, !vec)
      %fm3sl = arith.select %use3, %fm3l, %zeroVec : !vec
      %fm3sh = arith.select %use3, %fm3h, %zeroVec : !vec
      %fO0l = arith.xori %fA1l, %fm1sl : !vec
      %fO0h = arith.xori %fA1h, %fm1sh : !vec
      %fO1l = arith.xori %fB1l, %fO0l : !vec
      %fO1h = arith.xori %fB1h, %fO0h : !vec
      %fO2l = arith.xori %fC1l, %fm3sl : !vec
      %fO2h = arith.xori %fC1h, %fm3sh : !vec
      %fO3l = arith.xori %fD1l, %fO2l : !vec
      %fO3h = arith.xori %fD1h, %fO2h : !vec

      // The four buffers the call writes, and the same eight stores for both butterflies.
      %O0l = arith.select %inverse, %iO0l, %fO0l : !vec
      %O0h = arith.select %inverse, %iO0h, %fO0h : !vec
      %O1l = arith.select %inverse, %iO1l, %fO1l : !vec
      %O1h = arith.select %inverse, %iO1h, %fO1h : !vec
      %O2l = arith.select %inverse, %iACl, %fO2l : !vec
      %O2h = arith.select %inverse, %iACh, %fO2h : !vec
      %O3l = arith.select %inverse, %iBDl, %fO3l : !vec
      %O3h = arith.select %inverse, %iBDh, %fO3h : !vec
      func.call @shardstore(%a0, %c0, %O0l) : (!p, index, !vec) -> ()
      func.call @shardstore(%a0, %c1, %O0h) : (!p, index, !vec) -> ()
      func.call @shardstore(%a1, %c0, %O1l) : (!p, index, !vec) -> ()
      func.call @shardstore(%a1, %c1, %O1h) : (!p, index, !vec) -> ()
      func.call @shardstore(%a2, %c0, %O2l) : (!p, index, !vec) -> ()
      func.call @shardstore(%a2, %c1, %O2h) : (!p, index, !vec) -> ()
      func.call @shardstore(%a3, %c0, %O3l) : (!p, index, !vec) -> ()
      func.call @shardstore(%a3, %c1, %O3h) : (!p, index, !vec) -> ()
    }
  }
  func.return
}
