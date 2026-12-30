package reedsolomon

import (
	"io"
	"sync"
)

// StreamEncoder is the encoder of one shape that reads its shards from [io.Reader] values and writes
// its shards to [io.Writer] values. A caller uses a StreamEncoder when the shards of a block do not fit
// in memory at once, or already live behind a reader or a writer. [NewStream] builds one and
// [NewStreamC] builds one that hands the shards of a round to a goroutine each.
//
// Every method works on one block and keeps a buffer of [WithStreamBlockSize] bytes per shard to itself
// while the method runs. The bytes of a block therefore go through in rounds of that size instead of
// all at once. A shard list is the data shards of the block followed by its parity shards. A method
// that reads a whole block asks every reader of the list for as many bytes as the first reader gave.
// Where a reader of a shard fails, the call answers a [StreamReadError] naming that shard. Where a
// writer of a shard fails, the call answers a [StreamWriteError] naming that shard.
//
// The in-memory [Encoder] of the same shape does the same work on shards the caller already holds. The
// in-memory [Encoder] is the faster of the two wherever the shards fit in memory, because a stream call
// pays for its first round before it codes a byte.
type StreamEncoder interface {
	// Encode fills the parity of the blocks that the readers of data hold into the writers of parity.
	// Every reader of data hands over as many bytes as the first one. Every writer of parity takes as
	// many bytes as the reader of shard 0 gave, so the parity of a block is as long as the block.
	Encode(data []io.Reader, parity []io.Writer) error

	// Verify reports whether the parity shards that the readers of shards hold are the parity bytes of
	// the data shards of the block. Every reader hands over as many bytes as the first one.
	Verify(shards []io.Reader) (ok bool, err error)

	// Reconstruct rebuilds the shards of a block that the readers of valid do not hold, and writes
	// what it rebuilt to the writers of fill. A shard is missing where its reader is nil and its
	// writer is not, and one list index cannot be read and filled at once, which
	// [ErrReconstructMismatch] reports. A caller that leaves every parity writer nil asks for the data
	// of the block only. What a reconstruction wrote is not checked; Verify does that.
	Reconstruct(valid []io.Reader, fill []io.Writer) error

	// Split writes the data shards of the object that data holds to the writers of dst, size bytes in
	// all. The last shard is padded with zeros to the length of the shards before it, so every writer
	// takes the same count. Zeros also take the place of bytes that data lacks, as long as the parity
	// shards of the shape could hold those bytes. A negative size is an [ErrInvalidInput].
	Split(data io.Reader, dst []io.Writer, size int64) error

	// Join writes outSize bytes of the object that the readers of shards hold to dst, which is the
	// inverse of Split and reads the data shards only. Where the shards together hold fewer bytes than
	// outSize, the call reports [ErrShortData]. A negative outSize is an [ErrInvalidInput].
	Join(dst io.Writer, shards []io.Reader, outSize int64) (err error)
}

var _ StreamEncoder = &streamEncoder{}

// streamEncoder is the streaming encoder of one shape. A streamEncoder holds the matrix codec that
// codes the blocks and the length of a round. A streamEncoder also holds the pair of functions that
// fill and empty the shard buffers of a round. One value serves any number of goroutines, as the
// codecs of [New] do.
type streamEncoder struct {
	// r is the matrix codec that codes every block, and that names the shape the encoders of both
	// lists of a call have to match.
	r *reedSolomon
	// blockSize is the number of bytes one round fills in every shard buffer.
	blockSize int
	// fillShards fills the shard buffers of one round from a list of readers.
	fillShards func(dst [][]byte, in []io.Reader) error
	// drainShards hands the shard buffers of one round to a list of writers.
	drainShards func(out []io.Writer, in [][]byte) error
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
// NewStream reports [ErrMaxShardNum] when dataShards plus parityShards is more than 256, and the error
// of [New] for any other shape that cannot be built.
func NewStream(dataShards, parityShards int, opts ...Option) (StreamEncoder, error) {
	if dataShards+parityShards > maxShards {
		return nil, ErrMaxShardNum
	}
	var cfg config
	for _, opt := range opts {
		opt(&cfg)
	}
	block := cfg.stream.blockSize
	if block == 0 {
		block = cfg.shardSize
	}
	if block <= 0 {
		block = defaultStreamBlockSize
	}
	// A codec that no option sized decides its goroutine count from the length of a round. The
	// goroutine count of [WithAutoGoroutines] is meant for a shard of that length, and a shard of a
	// block is as long as the block reaches.
	if cfg.shardSize == 0 && cfg.maxGoroutines == 0 {
		withAuto := make([]Option, len(opts), len(opts)+1)
		copy(withAuto, opts)
		opts = append(withAuto, WithAutoGoroutines(block))
	}

	// The streaming encoder codes through the matrix codec of the package, which is what [New] builds
	// for a shape that no digest option chose. A codec of another implementation has no shard list for
	// a round of a stream call to fill, so [ErrNotSupported] is the answer of such a shape.
	enc, err := New(dataShards, parityShards, opts...)
	rs, matrix := enc.(*reedSolomon)
	switch {
	case err != nil:
		return nil, err
	case !matrix:
		return nil, ErrNotSupported
	}
	s := &streamEncoder{r: rs, blockSize: block}
	s.rounds.New = func() any { return AllocAligned(rs.totalShards, block) }
	s.fillShards, s.drainShards = readShards, writeShards
	if cfg.stream.concReads {
		s.fillShards = readShardsAtOnce
	}
	if cfg.stream.concWrites {
		s.drainShards = writeShardsAtOnce
	}
	return s, nil
}

// NewStreamC builds the streaming encoder of a shape, which hands every shard of a round its own
// goroutine for as far as conReads and conWrites ask for it. Everything else, the options included,
// is as in [NewStream].
func NewStreamC(dataShards, parityShards int, conReads, conWrites bool, opts ...Option) (StreamEncoder, error) {
	withConc := make([]Option, len(opts), len(opts)+2)
	copy(withConc, opts)
	withConc = append(withConc, WithConcurrentStreamReads(conReads), WithConcurrentStreamWrites(conWrites))
	return NewStream(dataShards, parityShards, withConc...)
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

// Encode fills the parity of the blocks that the readers of data hold into the writers of parity.
// Every reader of data hands over as many bytes as the first one. Every writer of parity takes as many
// bytes as the readers gave, so a block of a million bytes leaves a million bytes at each writer.
//
// Encode reports [ErrTooFewShards] when data holds another count of readers than the data shards of
// the shape. Encode reports the same error when parity holds another count of writers than the parity
// shards of the shape. Encode reports [ErrShardNoData] when no reader holds a byte, and
// [ErrShardSize] when the readers of a round do not all hand over the same count. The error of a
// reader or a writer comes back wrapped in a [StreamReadError] or a [StreamWriteError] that names the
// shard.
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
		return true, s.drainShards(parity, out)
	})
	return err
}

// eachRound fills the buffers of filled from the readers of in, round after round, and hands the bytes per
// shard of every round to code. It ends with the readers, with the first error, or with the first round for
// which code answers false.
func (s *streamEncoder) eachRound(filled [][]byte, in []io.Reader, code func(size int) (bool, error)) (bool, error) {
	for coded := false; ; coded = true {
		err := s.fillShards(filled, in)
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

// Verify reports whether the parity shards that the readers of shards hold are the parity bytes of the
// data shards of the block. Verify works block by block and answers the question of [Encoder.Verify]
// for a caller whose shards are readers.
//
// Verify reports [ErrTooFewShards] when shards holds another count of readers than the shards of the
// shape. Verify reports [ErrShardNoData] when no reader holds a byte, and [ErrShardSize] when the
// readers of a round do not all hand over the same count. The error of a reader comes back in a
// [StreamReadError] that names the shard.
func (s *streamEncoder) Verify(shards []io.Reader) (bool, error) {
	if len(shards) != s.r.totalShards {
		return false, ErrTooFewShards
	}

	all := s.round()
	defer s.rounds.Put(all)
	return s.eachRound(all, shards, func(int) (bool, error) { return s.r.Verify(all) })
}

// Reconstruct rebuilds the shards of a block that the readers of valid do not hold and writes what
// Reconstruct rebuilt to the writers of fill. Reconstruct works block by block. A shard is missing
// where its reader is nil and its writer is not. Both lists cover every shard of the shape. A caller
// leaves a nil writer where the caller already has the shard and a nil reader where the caller does
// not. Where a caller leaves every parity writer nil, Reconstruct rebuilds the missing data
// shards only.
//
// Reconstruct reports [ErrTooFewShards] when either list holds another count than the shards of the
// shape, or when fewer readers hold a byte than there are data shards. Reconstruct reports
// [ErrReconstructMismatch] where one index of both lists holds a value, and [ErrShardNoData] when no
// reader holds a byte. The error of a reader or a writer comes back in a [StreamReadError] or a
// [StreamWriteError] naming the shard. [errSingular] says that the shards that were read do not
// determine the block.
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
		return true, s.drainShards(fill, all)
	})
	return err
}

// Split writes the data shards of the object that data holds to the writers of dst, size bytes in all.
// Every writer takes the length of a shard, rounded up. The writer of the last data shard therefore
// takes the zeros that pad the object to a whole number of shards.
//
// Split reports [ErrInvalidInput] when size is negative.
// Split reports [ErrShortData] when size is zero. Where data holds fewer bytes than size, zeros take
// their place and Split reports no error, as long as the parity shards of the shape could hold the
// missing bytes. Where more are missing, Split reports [ErrShortData] behind the shards it could fill.
// Where data holds more bytes than size, the padding of the last shard is made of those bytes. A caller
// that needs to know counts the bytes of data. Split
// reports [ErrInvShardNum] when dst holds another count of writers than the data shards of the shape,
// and a [StreamWriteError] naming the shard where a writer is nil. The error of a reader of data or of
// a writer of dst comes back as that error itself, because a copy between the two names no shard.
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

// Join writes outSize bytes of the object that the readers of shards hold to dst. Join is the inverse
// of [StreamEncoder.Split] and reads the data shards of the list only. A caller that lost a data
// reader rebuilds that shard with [StreamEncoder.Reconstruct] first.
//
// Join reports [ErrInvalidInput] when outSize is negative.
// Join reports [ErrTooFewShards] when shards holds fewer readers than the data shards of the shape.
// Join reports [ErrShortData] when the readers together hold fewer bytes than outSize. Join reports a
// [StreamReadError] naming the shard where a reader is nil and the bytes of the object are needed from
// that reader. The error of a reader or of dst comes back as that error itself.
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

	taken, err := io.CopyN(dst, io.MultiReader(data...), outSize)
	switch {
	case err == io.EOF:
		return ErrShortData
	case err != nil:
		return err
	case taken != outSize:
		return ErrShortData
	}
	return nil
}
