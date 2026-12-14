// The body of every GF(2^8) matrix multiply kernel, written once for every shape and every
// setting of the knobs.
//
// The kernel computes the following, for each block of B bytes of the n bytes of a shard.
//
//   out[i][start+o .. start+o+B-1] = XOR over j of c[j][i] * in[j][the same bytes]
//
// c[j][i] is the coefficient of input j in output i. * is the GF(2^8) multiply, and o runs over the
// blocks. matrix holds one 8x8 bit matrix per coefficient. The matrix of c[j][i] stands at word
// j*O+i, as genGFNIMatrix fills that word. The affine transform of that matrix on a byte is that
// multiply. in and out hold the slice headers of the Go slices. A slice header is 24 bytes. @slice
// reads those headers, so the layout of a Go slice header appears in one place. Bytes from
// start + B*(n/B) on stay untouched, as in the avo kernels. The avo kernels leave the tail of a
// shard to the caller.
//
// With the X knob at 1, the kernel adds into its outputs instead of overwriting them. The kernel
// reads each output at the address where the kernel writes, and XORs the sum above into the bytes
// that stood there.
//
// The loops, from the outside in:
//
//   for each block of B bytes:                     (scf.for, the count comes from n)
//     for j in 0..I:                               (affine.for, constant bound)
//       load the U data vectors of input j         (affine.for over u)
//       for i in 0..O:                             (affine.for)
//         c = coefficient of input j, output i     (@coef)
//         for u in 0..U:                           (affine.for)
//           acc[i][u] ^= mul(data[u], c)           (@mul, then arith.xori)
//     store acc[i][u] for every i and u, XORed into the bytes the output holds at X=1
//
// The accumulators are the iter_args of the loops. An accumulator is one vector that holds the data
// vector of every output and every u, and no memory. --affine-loop-unroll unrolls the constant
// loops, so the block loop holds straight-line code, as the kernels written by hand do. The target
// hooks @coef and @mul come from the file of the target of the kernel. @slice and @at come from
// common.mlir, and @loadv and @storev come from the same file. A target that can mask an access
// holds @loadvm and @storevm too. Those two are the same access of the bytes a call of n bytes
// leaves.
//
// The lower command writes the name, the shape and the knobs into this file, kernel by kernel. A
// line whose last comment is gf256: and the name of a marker, as gf256:cB, is a line the command
// rewrites. The file is whole MLIR as it stands. The file holds the 4 inputs, the 4 outputs and one
// data vector per input, and its coefficients are read before the block loop. The GFNI target is
// the target the file is written against. The markers are:
//
//   name              the name of the kernel function.
//   vec, coef,        the type of one data vector and of one coefficient. acc is the type of the
//   acc, data,        accumulators of one block, and data is the type of the data vectors of one
//   coefs             input. coefs is the type of the coefficients the kernel hoists out of the
//                     block loop.
//   cB, cW            the bytes one iteration covers and the bytes one data vector holds.
//   cO                the outputs, as a value the index arithmetic of the coefficient reads uses.
//   cK, forK          the H knob as a count: the number of coefficients the kernel reads before the
//                     block loop. The count is the constant that says which of them reach their use
//                     from there, and the count is the bound of the loop that reads them. The count
//                     of all of them reads every coefficient before the loop. The count of none
//                     reads each coefficient inside the loop right before its use.
//   cX                the X knob: 1 XORs what the kernel writes into the bytes the output already
//                     holds, and 0 overwrites those bytes.
//   forI, forO, forU  the bound of a constant loop, from the shape and from the U knob.
//   blocks            the count of iterations: the bytes of the call divided by the bytes of one
//                     iteration, or rounded up to one when the last iteration is masked.
//   loadv, storev     the access of one data vector, the masked one for a masked kernel.

!vec = vector<64 x i8> // gf256:vec
!coef = vector<64 x i8> // gf256:coef
!acc = vector<4 x 1 x 64 x i8> // gf256:acc
!data = vector<1 x 64 x i8> // gf256:data
!coefs = vector<4 x 4 x 64 x i8> // gf256:coefs

func.func @mulGFNI_4x4_64_mlir_u1h(%matrix: !p, %in: !p, %out: !p, %start: index, %n: index) { // gf256:name
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index

  // One iteration of the block loop covers B bytes, and one data vector W of them.
  %cB = arith.constant 64 : index // gf256:cB
  %cW = arith.constant 64 : index // gf256:cW
  %cO = arith.constant 4 : index // gf256:cO

  // The H knob, as the count of coefficients the block loop holds. %fits folds, and the
  // arith.select of the coefficient below folds with it, so a kernel keeps one of the two ways a
  // coefficient reaches its use. A coefficient whose word lies below %cK is read by the loop that
  // runs before the block loop. The rest are read inside the block loop, right before their use.
  // The count of all of them is the setting that holds every coefficient, and the count of none is
  // the setting that holds no coefficient at all.
  %cK = arith.constant 16 : index // gf256:cK

  // The X knob. At 1 the kernel adds into its outputs. What the kernel stores at an output is the
  // result XORed into the bytes that stood there before the call. At 0 the kernel overwrites those
  // bytes.
  %cX = arith.constant 0 : index // gf256:cX
  %keepOld = arith.cmpi ne, %cX, %c0 : index

  %zeroAcc = arith.constant dense<0> : !acc
  %zeroVec = arith.constant dense<0> : !vec
  %zeroData = arith.constant dense<0> : !data
  %zeroCoef = arith.constant dense<0> : !coefs

  // The coefficients the block loop holds, each at the word of its input and its output, read in
  // the order of those words. The loop runs over the count of the H knob and nothing else, so a
  // coefficient the kernel leaves to the block loop is read by no loop at all. The place of such a
  // coefficient in %hoisted stays at zero. The extract of that place below reaches nothing, and the
  // read of the coefficient goes with the extract.
  %hoisted = affine.for %hw = 0 to 16 iter_args(%ac = %zeroCoef) -> !coefs { // gf256:forK
    %hm = func.call @coef(%matrix, %hw) : (!p, index) -> !coef
    %hj = arith.divui %hw, %cO : index
    %hk = arith.remui %hw, %cO : index
    %hr = vector.insert %hm, %ac [%hj, %hk] : !coef into !coefs
    affine.yield %hr : !coefs
  }

  // The blocks of B bytes of the shard. The tail that the avo kernels leave to the caller goes with
  // these blocks. With U at 2, a kernel handles 128 bytes per iteration and leaves the last 127
  // bytes of them or fewer alone.
  %blocks = arith.divui %n, %cB : index // gf256:blocks
  scf.for %b = %c0 to %blocks step %c1 {
    %o = arith.muli %b, %cB : index

    %acc = affine.for %j = 0 to 4 iter_args(%aj = %zeroAcc) -> !acc { // gf256:forI
      // The data pointer of input j, moved to start.
      %pj0 = func.call @slice(%in, %j) : (!p, index) -> !p
      %pj = func.call @at(%pj0, %start) : (!p, index) -> !p

      // The U data vectors of input j of this block.
      %data = affine.for %u = 0 to 1 iter_args(%ad = %zeroData) -> !data { // gf256:forU
        %du = arith.muli %u, %cW : index
        %do = arith.addi %o, %du : index
        %d = func.call @loadv(%pj, %do) : (!p, index) -> !vec // gf256:loadv
        %dr = vector.insert %d, %ad [%u] : !vec into !data
        affine.yield %dr : !data
      }

      %ai = affine.for %i = 0 to 4 iter_args(%ai0 = %aj) -> !acc { // gf256:forO
        // The coefficient of input j and output i, which is word j*O+i of the matrix. The kernel
        // reads the coefficient before the block loop while the word lies below the count of the H
        // knob. With a count below the word, the kernel reads the coefficient here, right before
        // its use.
        %w0 = arith.muli %j, %cO : index
        %w = arith.addi %w0, %i : index
        %inloop = func.call @coef(%matrix, %w) : (!p, index) -> !coef
        %before = vector.extract %hoisted[%j, %i] : !coef from !coefs
        %fits = arith.cmpi slt, %w, %cK : index
        %cf = arith.select %fits, %before, %inloop : !coef

        %au = affine.for %u = 0 to 1 iter_args(%au0 = %ai0) -> !acc { // gf256:forU
          %d = vector.extract %data[%u] : !vec from !data
          %m = func.call @mul(%d, %cf) : (!vec, !coef) -> !vec
          %old = vector.extract %au0[%i, %u] : !vec from !acc
          %nx = arith.xori %old, %m : !vec
          %ur = vector.insert %nx, %au0 [%i, %u] : !vec into !acc
          affine.yield %ur : !acc
        }
        affine.yield %au : !acc
      }
      affine.yield %ai : !acc
    }

    // The outputs, the data vector of every output and every u of the block.
    affine.for %i = 0 to 4 { // gf256:forO
      // The data pointer of output i, moved to start.
      %qi0 = func.call @slice(%out, %i) : (!p, index) -> !p
      %qi = func.call @at(%qi0, %start) : (!p, index) -> !p
      affine.for %u = 0 to 1 { // gf256:forU
        %uo = arith.muli %u, %cW : index
        %oo = arith.addi %o, %uo : index
        %v = vector.extract %acc[%i, %u] : !vec from !acc
        // The bytes the output holds here. With the X knob at 0, those bytes reach nothing.
        // %keepOld is a constant, so the select folds to the zero vector. The XOR with the zero
        // vector folds, and the load of the output goes with that XOR.
        %was = func.call @loadv(%qi, %oo) : (!p, index) -> !vec
        %into = arith.select %keepOld, %was, %zeroVec : !vec
        %res = arith.xori %v, %into : !vec
        func.call @storev(%qi, %oo, %res) : (!p, index, !vec) -> () // gf256:storev
      }
    }
  }
  func.return
}
