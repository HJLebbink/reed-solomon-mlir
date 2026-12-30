// The body of every table kernel of the GF(2^8) matrix multiply.
//
// For every pass of #pass bytes, the kernel computes
//
//   out[i][o ..] = XOR over j of c[j][i] * in[j][o ..]
//
// c[j][i] is coefficient j*O+i of matrix. in and out are arrays of Go slice headers. With #add at 1, the kernel
// XORs the sum into the bytes that the output holds.
//
// The loops, from the outside in:
//
//   for each pass                             (scf.for, the count comes from n)
//     for each input j                        (affine.for, a constant bound)
//       load the U data vectors of input j
//       for each output i
//         for each data vector u
//           acc[i][u] ^= data[u] * c[j][i]
//     store acc[i][u] for every i and u
//
// mlir-opt unrolls every loop with a constant bound, so the block loop holds straight-line code. The
// accumulators are one vector that the loops carry, so no accumulator touches memory.

func.func @kernel(%matrix: !p, %in: !p, %out: !p, %start: index, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cPass = arith.constant #pass
  %cWidth = arith.constant #width
  %cOutputs = arith.constant #outputs

  // Every condition on a value of the generator is a constant. The select that reads it folds, and the
  // operations of the arm that is not taken go away.
  %cHeld = arith.constant #held
  %cAdd = arith.constant #add
  %adds = arith.cmpi ne, %cAdd, %c0 : index

  %zeroAcc = arith.constant dense<0> : !acc
  %zeroVec = arith.constant dense<0> : !vec
  %zeroData = arith.constant dense<0> : !data
  %zeroCoefs = arith.constant dense<0> : !coefs

  // The first #held coefficients, which the kernel reads before the block loop and keeps.
  %held = affine.for %w = 0 to #K() iter_args(%a = %zeroCoefs) -> !coefs {
    %c = func.call @coef(%matrix, %w) : (!p, index) -> !coef
    %j = arith.divui %w, %cOutputs : index
    %i = arith.remui %w, %cOutputs : index
    %r = vector.insert %c, %a [%j, %i] : !coef into !coefs
    affine.yield %r : !coefs
  }

  %blocks = func.call @blocks(%n, %cPass) : (index, index) -> index
  scf.for %b = %c0 to %blocks step %c1 {
    %o = arith.muli %b, %cPass : index

    %acc = affine.for %j = 0 to #I() iter_args(%aj = %zeroAcc) -> !acc {
      %pj0 = func.call @slice(%in, %j) : (!p, index) -> !p
      %pj = func.call @at(%pj0, %start) : (!p, index) -> !p

      %data = affine.for %u = 0 to #U() iter_args(%ad = %zeroData) -> !data {
        %du = arith.muli %u, %cWidth : index
        %do = arith.addi %o, %du : index
        %d = func.call @load(%pj, %do, %n) : (!p, index, index) -> !vec
        %r = vector.insert %d, %ad [%u] : !vec into !data
        affine.yield %r : !data
      }

      %ai = affine.for %i = 0 to #O() iter_args(%ai0 = %aj) -> !acc {
        // A coefficient that the kernel did not keep is read here, right before its use.
        %w0 = arith.muli %j, %cOutputs : index
        %w = arith.addi %w0, %i : index
        %here = func.call @coef(%matrix, %w) : (!p, index) -> !coef
        %kept = vector.extract %held[%j, %i] : !coef from !coefs
        %keeps = arith.cmpi slt, %w, %cHeld : index
        %c = arith.select %keeps, %kept, %here : !coef

        %au = affine.for %u = 0 to #U() iter_args(%au0 = %ai0) -> !acc {
          %d = vector.extract %data[%u] : !vec from !data
          %m = func.call @mul(%d, %c) : (!vec, !coef) -> !vec
          %old = vector.extract %au0[%i, %u] : !vec from !acc
          %new = arith.xori %old, %m : !vec
          %r = vector.insert %new, %au0 [%i, %u] : !vec into !acc
          affine.yield %r : !acc
        }
        affine.yield %au : !acc
      }
      affine.yield %ai : !acc
    }

    affine.for %i = 0 to #O() {
      %qi0 = func.call @slice(%out, %i) : (!p, index) -> !p
      %qi = func.call @at(%qi0, %start) : (!p, index) -> !p
      affine.for %u = 0 to #U() {
        %du = arith.muli %u, %cWidth : index
        %do = arith.addi %o, %du : index
        %v = vector.extract %acc[%i, %u] : !vec from !acc
        %was = func.call @load(%qi, %do, %n) : (!p, index, index) -> !vec
        %into = arith.select %adds, %was, %zeroVec : !vec
        %r = arith.xori %v, %into : !vec
        func.call @store(%qi, %do, %r, %n) : (!p, index, !vec, index) -> ()
      }
    }
  }
  func.return
}
