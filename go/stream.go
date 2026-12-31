package reedsolomon

import (
	"io"
	"slices"
	"sync"
)

// StreamEncoder codes a block whose shards come from readers and go to writers, for example files or connections. Only
// a part of every shard is in memory at a time; see [WithStreamBlockSize]. [NewStream] builds it. An [Encoder] is
// faster for a block that fits in memory.
//
// A list holds one reader or writer per data shard and then one per parity shard. All readers must hold the same count
// of bytes.
//
// These errors mean the same in every method:
//
//   - [ErrTooFewShards]: a list has the wrong length, or too few readers have data for a rebuild.
//   - [ErrShardNoData]: no reader has data.
//   - [ErrShardSize]: one reader ends before another.
//   - [StreamReadError] and [StreamWriteError]: a reader or a writer failed. The error names its place in the list.
type StreamEncoder interface {
	// Encode reads the data shards and writes the parity shards.
	Encode(data []io.Reader, parity []io.Writer) error

	// Verify reads all shards and reports whether the parity matches the data.
	Verify(shards []io.Reader) (ok bool, err error)

	// Reconstruct reads the shards that are left and writes the missing ones. A missing shard has nil in valid and a
	// writer in fill. A shard with nil in both stays missing, and one with a reader and a writer is an
	// [ErrReconstructMismatch].
	//
	// An error can come after a part of the output is written. Reconstruct does not check the shards that it reads.
	// Verify does that.
	Reconstruct(valid []io.Reader, fill []io.Writer) error

	// Split cuts the first size bytes of data into data shards and writes them. All shards get the same length. Behind
	// the last of the size bytes, the shard is filled with what data still holds, and then with zeros.
	//
	// When data ends early, zeros also replace the missing bytes, up to the count of bytes that the parity shards could
	// hold. If more are missing, Split returns [ErrShortData] after it wrote the shards that it could fill.
	//
	// Split returns [ErrShortData] for a size of 0, [ErrInvalidInput] for a negative size, and [ErrInvShardNum] when
	// dst does not hold one writer per data shard. An error of data or of a writer comes back as it is.
	Split(data io.Reader, dst []io.Writer, size int64) error

	// Join writes the first outSize bytes of the block to dst. It is the inverse of Split and reads only the data
	// shards.
	//
	// Join returns [ErrShortData] when the shards hold fewer bytes, [ErrInvalidInput] for a negative outSize, and a
	// [StreamReadError] for a data shard without a reader. An error of a reader or of dst comes back as it is.
	Join(dst io.Writer, shards []io.Reader, outSize int64) (err error)
}

var _ StreamEncoder = &streamEncoder{}

type streamEncoder struct {
	r *reedSolomon
	streamSettings
	// rounds holds lists of buffers, one buffer per shard.
	rounds sync.Pool
}

// NewStream builds a [StreamEncoder]. It takes the options of [New], with the same matrix by default, and reads and
// writes the shards one by one unless [WithConcurrentStreams] is set.
//
// It returns the errors of New, [ErrMaxShardNum] for more than 256 shards, and [ErrNotSupported] for a Leopard codec.
func NewStream(dataShards, parityShards int, opts ...Option) (StreamEncoder, error) {
	if dataShards+parityShards > maxShards {
		return nil, ErrMaxShardNum
	}
	var cfg config
	for _, opt := range opts {
		opt(&cfg)
	}
	settings := cfg.stream
	if settings.blockSize == 0 {
		settings.blockSize = cfg.shardSize
	}
	if settings.blockSize <= 0 {
		settings.blockSize = defaultStreamBlockSize
	}
	// Every call of the codec gets shards of one round, so that length is the best guess for the goroutines.
	if cfg.shardSize == 0 && cfg.maxGoroutines == 0 {
		opts = append(slices.Clip(opts), WithAutoGoroutines(settings.blockSize))
	}
	enc, err := New(dataShards, parityShards, opts...)
	if err != nil {
		return nil, err
	}
	rs, matrix := enc.(*reedSolomon)
	if !matrix {
		return nil, ErrNotSupported
	}
	s := &streamEncoder{r: rs, streamSettings: settings}
	s.rounds.New = func() any { return AllocAligned(rs.totalShards, s.blockSize) }
	return s, nil
}

// NewStreamC is [NewStream] with [WithConcurrentStreamReads] and [WithConcurrentStreamWrites].
func NewStreamC(dataShards, parityShards int, conReads, conWrites bool, opts ...Option) (StreamEncoder, error) {
	opts = append(slices.Clip(opts), WithConcurrentStreamReads(conReads), WithConcurrentStreamWrites(conWrites))
	return NewStream(dataShards, parityShards, opts...)
}

// round returns a buffer per shard. The caller puts the list back into rounds.
func (s *streamEncoder) round() [][]byte {
	all := s.rounds.Get().([][]byte)
	for i := range all {
		all[i] = all[i][:s.blockSize]
	}
	return all
}

func (s *streamEncoder) Encode(data []io.Reader, parity []io.Writer) error {
	if len(data) != s.r.dataShards || len(parity) != s.r.parityShards {
		return ErrTooFewShards
	}

	all := s.round()
	defer s.rounds.Put(all)
	in, out := all[:s.r.dataShards], all[s.r.dataShards:]
	_, err := s.eachRound(in, data, func(size int) (bool, error) {
		for i := range out {
			out[i] = out[i][:size]
		}
		if err := s.r.Encode(all); err != nil {
			return false, err
		}
		return true, writeShards(parity, out, s.concWrites)
	})
	return err
}

// eachRound fills the buffers from the readers, round by round, and calls code with the bytes per shard. It stops at
// the end of the readers, at an error, or when code returns false.
func (s *streamEncoder) eachRound(filled [][]byte, in []io.Reader, code func(size int) (bool, error)) (bool, error) {
	for coded := false; ; coded = true {
		err := readShards(filled, in, s.concReads)
		switch {
		case err == io.EOF && coded:
			return true, nil
		case err == io.EOF:
			return false, ErrShardNoData
		case err != nil:
			return false, err
		}
		if ok, err := code(shardSize(filled)); !ok || err != nil {
			return ok, err
		}
	}
}

func (s *streamEncoder) Verify(shards []io.Reader) (bool, error) {
	if len(shards) != s.r.totalShards {
		return false, ErrTooFewShards
	}

	all := s.round()
	defer s.rounds.Put(all)
	return s.eachRound(all, shards, func(int) (bool, error) { return s.r.Verify(all) })
}

func (s *streamEncoder) Reconstruct(valid []io.Reader, fill []io.Writer) error {
	total := s.r.totalShards
	if len(valid) != total || len(fill) != total {
		return ErrTooFewShards
	}

	all := s.round()
	defer s.rounds.Put(all)

	// Rebuilding the parity costs time, so it happens only when a parity shard has a writer.
	dataOnly := true
	for i := range valid {
		switch {
		case valid[i] != nil && fill[i] != nil:
			return ErrReconstructMismatch
		case i >= s.r.dataShards && fill[i] != nil:
			dataOnly = false
		}
	}

	rebuild := s.r.Reconstruct
	if dataOnly {
		rebuild = s.r.ReconstructData
	}
	_, err := s.eachRound(all, valid, func(int) (bool, error) {
		if err := rebuild(all); err != nil {
			return false, err
		}
		return true, writeShards(fill, all, s.concWrites)
	})
	return err
}

func (s *streamEncoder) Split(data io.Reader, dst []io.Writer, size int64) error {
	if size < 0 {
		return ErrInvalidInput
	}
	if size == 0 {
		return ErrShortData
	}
	if len(dst) != s.r.dataShards {
		return ErrInvShardNum
	}
	for i, sink := range dst {
		if sink == nil {
			return StreamWriteError{Err: ErrShardNoData, Stream: i}
		}
	}

	// The parity shards add no bytes here. Their size only sets how many missing bytes Split accepts.
	per := (size + int64(s.r.dataShards) - 1) / int64(s.r.dataShards)
	if per < 1 {
		// The sum above wrapped around.
		return ErrShortData
	}
	behind := int64(s.r.totalShards)*per - size
	src := io.MultiReader(data, io.LimitReader(zeroBytes{}, behind))
	buf := make([]byte, min(per, 32<<10))
	for i := range dst {
		taken, err := io.CopyBuffer(dst[i], io.LimitReader(src, per), buf)
		switch {
		case err != nil:
			return err
		case taken != per:
			return ErrShortData
		}
	}
	return nil
}

func (s *streamEncoder) Join(dst io.Writer, shards []io.Reader, outSize int64) error {
	if outSize < 0 {
		return ErrInvalidInput
	}
	if len(shards) < s.r.dataShards {
		return ErrTooFewShards
	}
	data := shards[:s.r.dataShards]
	for i := range data {
		if data[i] == nil {
			return StreamReadError{Err: ErrShardNoData, Stream: i}
		}
	}

	// CopyN returns io.EOF when the readers end early.
	_, err := io.CopyN(dst, io.MultiReader(data...), outSize)
	if err == io.EOF {
		return ErrShortData
	}
	return err
}
