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
		// All shards are data shards, and the caller has them all.
		return nil
	}
	valid = valid[:rs.dataShards]
	decode, err := rs.decodeMatrix(valid)
	if err != nil {
		return err
	}

	// known is apart from size, because an input can have a length of 0.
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

	// A shard that comes in another call adds its part there.
	inputs := scratch.inputs
	for _, index := range valid {
		if carried := input[index]; carried != nil {
			inputs = append(inputs, carried)
		}
	}
	if len(inputs) == 0 {
		return nil
	}

	// rebuildRow writes a coefficient for each of the valid shards. The loop below it keeps those of the shards that
	// this call has.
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

// mergeDecoded adds input to dst. It checks every pair first, because the caller could not repeat a call that stopped
// in the middle: adding a shard twice removes it again.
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
