package reedsolomon

import (
	"errors"
	"fmt"
)

// DecodeIdx adds the shards that input holds to the partial decoding in dst. A reader uses DecodeIdx to
// rebuild the shards of a block as the shards arrive, instead of in one call.
//
// expectInput names the shards that will be handed in, one entry per shard of the shape. The caller
// hands every one of those shards exactly once, in any order, in one call or in several. dst holds a
// shard for every shard to rebuild, filled with zeros before the first call, and nil elsewhere. Where
// expectInput is nil, the call merges instead. input then holds the very slices that dst holds, and the call adds
// each pair together.
//
// DecodeIdx reports:
//
//   - a joined [ErrInvalidInput] where an argument does not have the shape the call was told to be
//     given.
//   - a joined [ErrTooFewShards] where expectInput marks fewer shards than the shape has data shards.
//   - a joined [ErrInvalidShardSize] where the shards of one call are not all as long as each other.
//   - the error of [invert] where the expected shards do not determine the block.
func (rs *reedSolomon) DecodeIdx(dst [][]byte, expectInput []bool, input [][]byte) error {
	if expectInput == nil {
		return rs.mergeDecoded(dst, input)
	}
	if len(expectInput) != rs.totalShards {
		return errors.Join(ErrInvalidInput, fmt.Errorf("expectInput length %d, expected %d",
			len(expectInput), rs.totalShards))
	}
	if len(dst) != rs.totalShards {
		return errors.Join(ErrInvalidInput, fmt.Errorf("dst length %d, expected %d (totalShards)",
			len(dst), rs.totalShards))
	}
	if len(input) != rs.totalShards {
		return errors.Join(ErrInvalidInput, fmt.Errorf("input length %d, expected %d (totalShards)",
			len(input), rs.totalShards))
	}
	for i, shard := range input {
		if shard != nil && !expectInput[i] {
			return errors.Join(ErrInvalidInput, fmt.Errorf("unexpected input at index %d (not marked in expectInput)", i))
		}
	}
	for i, expected := range expectInput {
		if expected && dst[i] != nil {
			return errors.Join(ErrInvalidInput, fmt.Errorf("dst[%d] should be nil (marked as input in expectInput)", i))
		}
	}

	// The lists of the coding come from the pool of the package. A reader that decodes block after block
	// of one pattern therefore allocates nothing for the coding of a block.
	scratch := gf256ScratchTake(rs.totalShards, rs.totalShards*rs.dataShards)
	defer scratch.put()

	// The first dataShards of the expected shards determine the block, and the decoder inverts their
	// rows. The shards behind them add nothing, so the coding leaves them out.
	valid := scratch.valid[:0]
	for i, expected := range expectInput {
		if expected {
			valid = append(valid, i)
		}
	}
	if len(valid) < rs.dataShards {
		return errors.Join(ErrTooFewShards, fmt.Errorf("%d valid shards marked in expectInput, need at least %d",
			len(valid), rs.dataShards))
	}
	if rs.parityShards == 0 {
		// Every shard is a data shard that the caller has, and the codec has no matrix.
		return nil
	}
	valid = valid[:rs.dataShards]
	decode, err := rs.decodeMatrix(valid)
	if err != nil {
		return err
	}

	// The length of the block is the length of an input, tracked apart from the length itself. An input
	// cut to zero length is then a shard of zero length, not a shard that is missing.
	size := 0
	known := false
	for i, shard := range input {
		if shard == nil {
			continue
		}
		if !known {
			size, known = len(shard), true
			continue
		}
		if len(shard) != size {
			return errors.Join(ErrInvalidShardSize, fmt.Errorf("input[%d] size %d != expected size %d",
				i, len(shard), size))
		}
	}
	for i, shard := range dst {
		if shard != nil && len(shard) != size {
			return errors.Join(ErrInvalidShardSize, fmt.Errorf("dst[%d] size %d != expected size %d",
				i, len(shard), size))
		}
	}

	// Only the shards this call carries are inputs. The rows of the coding therefore keep the columns of
	// those inputs and drop the rest. One call can then add one shard of the block.
	inputs := scratch.inputs[:0]
	columns := scratch.columns[:0]
	for col, index := range valid {
		if carried := input[index]; carried != nil {
			inputs = append(inputs, carried)
			columns = append(columns, col)
		}
	}
	if len(inputs) == 0 {
		return nil
	}

	// Every input the call carries is one column of the matrix of the coding. The coefficients of the
	// coding are the kept columns of one row per shard dst wants to hold, laid out one row behind the
	// other. row holds one of those rows at its full width while the kept columns of it are copied.
	toWrite := 0
	for _, shard := range dst {
		if shard != nil {
			toWrite++
		}
	}
	if toWrite == 0 {
		return nil
	}
	coefs := scratch.coefs[:toWrite*len(inputs)]
	row := scratch.row[:rs.dataShards]
	outputs := scratch.outputs[:toWrite]
	for written, i := 0, 0; i < len(dst); i++ {
		if dst[i] == nil {
			continue
		}
		if i < rs.dataShards {
			copy(row, decode[i])
		} else {
			multiplyRowWithMatrix(row, rs.parity[i-rs.dataShards], decode)
		}
		kept := coefs[written*len(inputs) : (written+1)*len(inputs)]
		for j, col := range columns {
			kept[j] = row[col]
		}
		outputs[written] = dst[i]
		written++
	}
	rs.codeMatrix(coefs, inputs, outputs, size, false, rs.splitRange)
	return nil
}

// mergeDecoded adds the shard pairs of dst and input together, which joins two partial decodings
// that each carry some of the shards of a block. The caller gives the very slices of dst in input,
// and the two slices of a pair have the same length. A call that reports an error changes no shard,
// because a second merge of a pair would take the first one out again.
func (rs *reedSolomon) mergeDecoded(dst, input [][]byte) error {
	if len(dst) != len(input) {
		return errors.Join(ErrInvalidInput, errors.New("dst and input must have same length for merging"))
	}
	for i, shard := range input {
		if shard == nil {
			continue
		}
		if dst[i] == nil {
			return errors.Join(ErrInvalidInput, fmt.Errorf("input[%d] provided but dst[%d] is nil", i, i))
		}
		if len(dst[i]) != len(shard) {
			return errors.Join(ErrInvalidShardSize, fmt.Errorf("dst[%d] size %d != input[%d] size %d",
				i, len(dst[i]), i, len(shard)))
		}
	}
	for i, shard := range input {
		if shard != nil {
			xorSlices(rs.xors, dst[i], shard)
		}
	}
	return nil
}
