// The body of the Leopard kernels, written once for every form of the family. The file holds the
// butterfly of two buffers and the butterfly of four buffers, and those two make up the family.
//
// A Leopard codec runs a radix-4 FFT over GF(2^16). The butterfly of that FFT needs the two-way
// butterfly and the multiply by one field constant.
//
// A shard holds its elements split rather than interleaved. In a block of 64 bytes, the bytes at 0
// to 31 hold the low bytes of 32 elements. The bytes at 32 to 63 hold the high bytes of those same
// elements. One data vector therefore holds the low bytes or the high bytes of W elements. The
// multiply of one element reads the four nibbles of both of its bytes. The hooks of a target
// therefore take and give the pair of vectors together.
//
// In the field, a sum is an XOR. The butterfly of the shards x and y with the constant c turns the
// pair (x, y) into (x + c*y, x + (c+1)*y).
//
// The four rows below name the forms the body writes. Each row gives the value the form multiplies,
// the new x of the form, and the value the form gives y.
//
//   fftDIT2      multiplies the y that was read,    x = x + c*y,     y = old y + new x.
//   ifftDIT2     multiplies x + y,                  x = x + c*(x+y), y takes x + y of the old pair.
//   mulgf16Xor   multiplies the y that was read,    x = x + c*y,     no second shard.
//   mulgf16      multiplies the y that was read,    x = c*y,         no second shard.
//
// The kernel stores the new x before the kernel settles the value of y. That store order is what
// makes these forms a butterfly. At the forward form y takes the new x, so y holds the product too.
//
// The comment above the four-buffer function writes down the four-buffer butterfly and its knobs.
//
// The loops, from the outside in:
//
//   for each group of cG bytes:                     (scf.for, the count comes from n)
//     for u in 0..U:                                (affine.for, constant bound)
//       read the low and the high vector of x and of y of block u
//       multiply one of them by the constant        (@mulpair, of the pair)
//       store the new x, and the new y where there is one
//
// @coefset reads the table set of the constant once, before the block loop. The kernel writes the
// shards and reads nothing but the shards and that table. The load of a table is an invariant one
// for that reason, and the four vectors of a table stay in registers through the loop.
//
// The lower command writes the name, the widths and the knobs into this file, kernel by kernel. A
// line whose last comment is leo: and the name of a marker, as leo:cB, is a line the command
// rewrites. The file is whole MLIR as it stands, holding the form of fftDIT2 on the 256-bit GFNI
// target the file is written against. The markers are:
//
//   name, name4     the name of the kernel function of the two-buffer butterfly, and of the
//                   four-buffer one. The lower command gives the function of this kernel the name of
//                   the kernel. The other function gets a name no caller reaches.
//   vec, coef       the type of one data vector and of the table set of one coefficient.
//   cB              the bytes one iteration of the U loop covers in each shard. Those bytes are the
//                   two sides of the elements one pair of data vectors holds. For a target the width
//                   of one side, cB is one block of a shard. For a target twice as wide, cB is two
//                   blocks.
//   cG              the bytes one iteration of the block loop covers: U blocks.
//   cC2, cC3        the 64-bit words before the second and the third constant inside the argument
//                   the four-buffer butterfly reads.
//   cX              the X knob. At 0 the kernel runs the forward butterfly of fftDIT2, at 1 the
//                   inverse butterfly of ifftDIT2, and at 2 no butterfly at all. The two multiply
//                   forms are the ones with no butterfly. The four-buffer function takes 0 or 1, for
//                   the two forms of that function.
//   cA              the A knob. At 1 the kernel writes the product above the bytes x holds, and at 0
//                   the kernel writes the product alone.
//   m1, m2, m3      the mask knobs of the four-buffer butterfly. At 0 the kernel multiplies with the
//                   constant of the slot, and at 1 the kernel leaves the multiply of that constant
//                   out.
//   forT, forU      the bound of a constant loop: forT is the bound of the table set and forU is the
//                   bound of the blocks of a group.
//   blocks          the count of iterations: the bytes of the call divided by the bytes of one
//                   iteration.

!vec = vector<32 x i8> // leo:vec
!coef = vector<4 x 32 x i8> // leo:coef

func.func @leoGFNI256_fftDIT2_32_u1(%x: !p, %y: !p, %table: !p, %n: index) { // leo:name
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index

  // One block of a shard holds the low bytes and the high bytes of the elements of that block. One
  // data vector of the target holds one side of as many of those blocks as the vector is wide. One
  // iteration of the block loop holds U data vectors of each shard.
  %cB = arith.constant 64 : index // leo:cB
  %cG = arith.constant 64 : index // leo:cG

  // The X knob. At 0 the multiply takes the y that was read, and y becomes the old y plus the new x.
  // At 1 the multiply takes x XOR y, and y takes the same sum. At 2 the kernel has no second shard.
  // The multiply then takes the y that was read, and the kernel writes only x.
  %cX = arith.constant 0 : index // leo:cX

  // The A knob. At 1 the product goes above the bytes x already holds. At 0 the kernel writes the
  // product alone, and the reads of x reach nothing.
  %cA = arith.constant 1 : index // leo:cA

  // The three conditions the knobs decide. Each condition is constant, so every arith.select below
  // folds. The arm a select leaves out goes with its operations.
  %butterfly = arith.cmpi slt, %cX, %c2 : index
  %forward = arith.cmpi eq, %cX, %c0 : index
  %inverse = arith.cmpi eq, %cX, %c1 : index
  %keepX = arith.cmpi ne, %cA, %c0 : index

  %zeroVec = arith.constant dense<0> : !vec
  %zeroTabs = arith.constant dense<0> : !coef

  // The table set of the one constant of the call, read before the block loop. @coefset of the
  // hooks of the target says what entry k of the set is. Entry k is the affine transform of one
  // 64-bit matrix word, or one 16-byte nibble table spread over both halves of the data-vector
  // register.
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
      // data vector together of the side of each block the vector spans, which is what the split
      // layout of the shard asks for. The low bytes of the elements of a block and their high bytes
      // stand 32 bytes apart. A vector wider than one side holds the sides of two blocks.
      %xLo = func.call @shardload(%px, %c0) : (!p, index) -> !vec
      %xHi = func.call @shardload(%px, %c1) : (!p, index) -> !vec
      %yLo = func.call @shardload(%py, %c0) : (!p, index) -> !vec
      %yHi = func.call @shardload(%py, %c1) : (!p, index) -> !vec

      // The sum the inverse butterfly multiplies, and the same sum as the value y takes.
      %sumLo = arith.xori %xLo, %yLo : !vec
      %sumHi = arith.xori %xHi, %yHi : !vec

      // The operand of the multiply: the sum at the inverse butterfly, the y that was read at
      // every other form.
      %mLo = arith.select %inverse, %sumLo, %yLo : !vec
      %mHi = arith.select %inverse, %sumHi, %yHi : !vec
      %pLo, %pHi = func.call @mulpair(%mLo, %mHi, %tabs) : (!vec, !vec, !coef) -> (!vec, !vec)

      // The new x: the product, with the bytes x held above the product where the A knob is on.
      // Where the A knob is off, the read of x above reaches nothing and goes.
      %intoLo = arith.select %keepX, %xLo, %zeroVec : !vec
      %intoHi = arith.select %keepX, %xHi, %zeroVec : !vec
      %newXLo = arith.xori %pLo, %intoLo : !vec
      %newXHi = arith.xori %pHi, %intoHi : !vec
      func.call @shardstore(%px, %c0, %newXLo) : (!p, index, !vec) -> ()
      func.call @shardstore(%px, %c1, %newXHi) : (!p, index, !vec) -> ()

      // The new y: the sum at the inverse butterfly, and at the forward butterfly the new x with
      // the old y above that new x. Where the X knob says the kernel has no second shard, the value
      // of y is the new x and the address of y is the address of x. The store below then writes
      // bytes the store above already wrote, and no store of that pair survives.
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

// The radix-4 butterfly of the same codec runs the layer of stride d and the layer of stride twice
// d of one group of four buffers. The kernel does both layers in one pass over those four buffers.
//
// The transform of leopard16_fft.go runs the two layers as four butterflies of two buffers each.
// Each of those butterflies reads its two buffers and writes them back. This kernel reads the four
// buffers once and writes them once, so the pair of layers costs one read and one write of a buffer
// instead of two of each.
//
// The three field constants of the group are the constants the four butterflies use. At the stride
// of d, c1 multiplies the pair of buffers 0 and 1, and c3 multiplies the pair of buffers 2 and 3.
// At the stride of twice d, c2 multiplies the pair of buffers 0 and 2 and the pair of buffers 1 and
// 3, so c2 reaches two multiplies. In the forward butterfly c2 multiplies the bytes read out of
// buffers 2 and 3. In the inverse butterfly c2 multiplies the results of the first layer.
//
// The caller hands the four buffers as the slice headers of a Go [][]byte, and @slice reads those
// headers. n is the count of bytes of each buffer that the call covers. The kernel writes whole
// blocks and leaves the bytes of a block count that is not whole to the caller, as the radix-2
// forms do. consts holds the blocks of the three constants laid end to end: the block of c1 first,
// the block of c2 above it and the block of c3 above that. @coefset of the target hands out each
// block.
//
// The three mask knobs say which of the three constants the kernel multiplies with. A skew entry of
// the zero element leaves its multiply out of the butterfly, because the product of the zero
// element adds nothing. The kernel of such a call reads no table for that constant. The two
// butterflies of the stride of twice d share the second constant, so one mask covers the two
// multiplies of that constant.
//
// At 1 the X knob picks the inverse butterfly of ifftDIT4. That butterfly multiplies the sum of a
// pair and gives that sum to the second buffer of the pair. At 0 the X knob picks the forward
// butterfly of fftDIT4. That butterfly multiplies a buffer that was read and gives the new value of
// the first buffer of a pair to the second buffer of that pair. Every condition below is constant,
// so the path the knob does not choose goes with its operations and the kernel holds one butterfly.
func.func @leoGFNI256_ifftDIT4_32_u1(%shards: !p, %consts: !p, %n: index) { // leo:name4
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index

  // One iteration of the block loop covers the same count of bytes of each buffer as the radix-2
  // body does. The two kernels of one family leave the same tail to the caller.
  %cB = arith.constant 64 : index // leo:cB
  %cG = arith.constant 64 : index // leo:cG

  // The 64-bit words one constant takes inside consts.
  %cC2 = arith.constant 8 : index // leo:cC2
  %cC3 = arith.constant 16 : index // leo:cC3

  // The X knob: 1 for the inverse butterfly, 0 for the forward one.
  %cX = arith.constant 1 : index // leo:cX
  %inverse = arith.cmpi eq, %cX, %c1 : index

  // The three mask knobs. At 0 the kernel multiplies with the constant, and at 1 the kernel leaves
  // the multiply of that constant out.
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

      // The inverse butterfly. The kernel first takes the sum of each pair of buffers. The kernel
      // then joins the two results of the first layer, and joins the two pair sums of the buffers.
      // The three multiplies of the two layers follow.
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

      // The forward butterfly. The first items are the two products of the second constant. The
      // next items are the two results of the first layer, and above them the products of the first
      // and the third constant.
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
