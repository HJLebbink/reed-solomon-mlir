package reedsolomon

import (
	"io"
	"slices"
	"sync"
)

// StreamEncoder is the encoder of one shape that reads its shards from [io.Reader] values and writes
// its shards to [io.Writer] values. A caller uses a StreamEncoder when the shards of a block do not fit
// in memory at once, or already live behind a reader or a writer. The in-memory [Encoder] of the same shape
// is the faster of the two wherever the shards fit in memory. [NewStream] builds a StreamEncoder, and
// [NewStreamC] builds one that hands the shards of a round to a goroutine each.
//
// The bytes of a block go through in rounds of [WithStreamBlockSize] bytes per shard, and a method keeps a buffer
// of that size per shard while it runs. A shard list is the data shards of the block followed by its parity
// shards, and every reader hands over as many bytes as the first one.
//
// These errors have one meaning in every call:
//
//   - [ErrTooFewShards]: a list does not hold the readers or the writers of the shape, or fewer readers hold a
//     byte than a rebuild needs.
//   - [ErrShardNoData]: no reader holds a byte.
//   - [ErrShardSize]: the readers of a round did not hand over the same count of bytes.
//   - [StreamReadError] and [StreamWriteError]: the reader or the writer of the shard they name failed.
type StreamEncoder interface {
	// Encode fills the parity of the block that the readers of data hold into the writers of parity. The parity
	// shards are as long as the data shards.
	Encode(data []io.Reader, parity []io.Writer) error

	// Verify reports whether the parity shards that the readers of shards hold are the parity bytes of
	// the data shards of the block.
	Verify(shards []io.Reader) (ok bool, err error)

	// Reconstruct rebuilds the shards of a block that the readers of valid do not hold, and writes
	// what it rebuilt to the writers of fill. A shard is missing where its reader is nil and its
	// writer is not, and one list index cannot be read and filled at once, which
	// [ErrReconstructMismatch] reports. A caller that leaves every parity writer nil asks for the data
	// of the block only. What a reconstruction wrote is not checked; Verify does that. [errSingular] says that
	// the shards that were read do not determine the block.
	Reconstruct(valid []io.Reader, fill []io.Writer) error

	// Split writes the data shards of the object that data holds to the writers of dst, size bytes in
	// all. The last shard is padded to the length of the shards before it, with the bytes that data holds behind
	// size and then with zeros. Zeros also take the place of bytes that data lacks, as long as the parity shards
	// of the shape could hold those bytes. Where more are missing, Split reports [ErrShortData] behind the shards
	// it could fill.
	//
	// Split reports [ErrInvalidInput] for a negative size, [ErrShortData] for a size of zero, and
	// [ErrInvShardNum] when dst does not hold one writer per data shard. The error of data or of a writer comes
	// back as that error itself.
	Split(data io.Reader, dst []io.Writer, size int64) error

	// Join writes outSize bytes of the object that the readers of shards hold to dst, which is the
	// inverse of Split and reads the data shards only. Where the shards together hold fewer bytes than
	// outSize, the call reports [ErrShortData]. A negative outSize is an [ErrInvalidInput], and a data shard without
	// a reader is a [StreamReadError]. The error of a reader or of dst comes back as that error itself.
	Join(dst io.Writer, shards []io.Reader, outSize int64) (err error)
}

var _ StreamEncoder = &streamEncoder{}

// streamEncoder is the streaming encoder of one shape. One value serves any number of goroutines.
type streamEncoder struct {
	// r is the matrix codec that codes every block.
	r *reedSolomon
	// streamSettings holds the bytes of a round and how a round reads and writes its shards.
	streamSettings
	// rounds holds the shard buffers of a round, every value one list per shard of the shape.
	rounds sync.Pool
}

// NewStream builds the streaming encoder of a shape, which codes its blocks through the matrix codec
// that [New] builds from the same options. The shards of a block are read and written one shard after
// the other; [NewStreamC] builds an encoder that does a shard each in a goroutine of its own.
//
// A round of a call fills [WithStreamBlockSize] bytes in every shard buffer. Where no block size was
// asked for, a round fills the shard length [WithAutoGoroutines] expects. Where neither option ran, a
// round fills [defaultStreamBlockSize] bytes.
//
// NewStream reports [ErrMaxShardNum] when dataShards plus parityShards is more than 256, [ErrNotSupported] for a
// Leopard codec, and the error of [New] for any other shape that cannot be built.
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
	// A codec that no option sized decides its goroutine count from the length of a round. The
	// goroutine count of [WithAutoGoroutines] is meant for a shard of that length, and a shard of a
	// block is as long as the block reaches.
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

// NewStreamC builds the streaming encoder of a shape, which hands every shard of a round its own
// goroutine for as far as conReads and conWrites ask for it. Everything else, the options included,
// is as in [NewStream].
func NewStreamC(dataShards, parityShards int, conReads, conWrites bool, opts ...Option) (StreamEncoder, error) {
	opts = append(slices.Clip(opts), WithConcurrentStreamReads(conReads), WithConcurrentStreamWrites(conWrites))
	return NewStream(dataShards, parityShards, opts...)
}

// round takes the shard buffers of one round out of the pool and cuts every one of them to the
// length of a round. The caller hands the list back with rounds.Put once it stopped writing into it,
// which no goroutine of the round does before the call that took it returned.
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

// eachRound fills the buffers of filled from the readers of in, round after round, and hands the bytes per
// shard of every round to code. It ends with the readers, with the first error, or with the first round for
// which code answers false.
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

	// A shard the caller wants written at a parity index asks for the parity of the block too. That
	// demand is the one difference between a reconstruction of the data of a block and a whole
	// reconstruction.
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

	// The object is read behind its last byte as far as a whole number of shards of every shard of the
	// shape reaches. A data shard that the object does not fill then still hands its writer the padding.
	per := (size + int64(s.r.dataShards) - 1) / int64(s.r.dataShards)
	if per < 1 {
		// The sum passed the range of an int64. No reader holds that many bytes.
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

	// CopyN ends in io.EOF where the readers hold fewer bytes.
	_, err := io.CopyN(dst, io.MultiReader(data...), outSize)
	if err == io.EOF {
		return ErrShortData
	}
	return err
}
