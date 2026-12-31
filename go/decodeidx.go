package reedsolomon

import (
	"errors"
	"fmt"
)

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

	scratch := gf256ScratchTake(rs.totalShards, rs.totalShards*rs.dataShards)
	defer scratch.put()

	// The first dataShards of the expected shards determine the block, and the decoder inverts their
	// rows. The shards behind them add nothing, so the coding leaves them out.
	valid := scratch.valid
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

	// Only the shards this call carries are inputs. One call can then add one shard of the block.
	inputs := scratch.inputs
	for _, index := range valid {
		if carried := input[index]; carried != nil {
			inputs = append(inputs, carried)
		}
	}
	if len(inputs) == 0 {
		return nil
	}

	// The coefficients of the coding are one row per shard dst wants to hold, one row behind the other. Each
	// row is written at its full width, and then keeps the columns of the inputs this call carries.
	coefs, outputs := scratch.coefs, scratch.outputs
	for i, shard := range dst {
		if shard == nil {
			continue
		}
		row := coefs[len(outputs)*len(inputs):][:rs.dataShards]
		rs.rebuildRow(row, i, decode)
		kept := 0
		for col, index := range valid {
			if input[index] != nil {
				row[kept] = row[col]
				kept++
			}
		}
		outputs = append(outputs, shard)
	}
	if len(outputs) > 0 {
		rs.code(coefs[:len(outputs)*len(inputs)], inputs, outputs, size, rs.splitRange(size), false)
	}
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
