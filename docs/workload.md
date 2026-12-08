# The workload that decides speed

The kernels of `go/` are tuned for the way MinIO stores an object. This document describes that
path. `BenchmarkBlock` and `BenchmarkGF256Block` of `go/` time it. A kernel replaces another only
when it is faster there.

## The block path

MinIO codes an object in blocks of 1 MiB, one block at a time:

1. MinIO reads the next 1 MiB of the object into one buffer. It reuses that buffer for every block.
2. `Split` cuts the buffer into the data shards and the parity shards. The buffer has room for
   twice the block, so the parity shards fit into it and `Split` copies nothing.
3. `Encode` fills the parity shards. MinIO then hashes and stores every shard.

MinIO builds the encoder with `WithAutoGoroutines` and the shard size.

## What the path means for a kernel

- **The data is in cache.** Step 1 has just written the data part of the buffer, so that part is
  most likely still in cache. The speed of a kernel on data in main memory does not decide.
- **The block size sets the shard size.** A shard holds 1 MiB divided by the count of data shards,
  rounded up.

  | Data shards | Shard size    |
  | ----------- | ------------- |
  | 12          | 87,382 bytes  |
  | 8           | 131,072 bytes |
  | 4           | 262,144 bytes |

- **Some shard sizes share cache sets.** When a shard holds a multiple of 4,096 bytes, the same
  byte of every shard falls into the same cache set. Upstream lays the shards back to back. With 8
  data shards and 4 parity shards, that layout costs 7% on an Intel Core i9-11900K and 25% on an Arm
  Cortex-X925. For such a shard size of 16 KiB or more, `Split` of `go/` puts a gap of one page and
  one cache line in front of every parity shard. It still copies nothing, because the parity
  shards hold no data yet. `go/stride.go` holds the rule.
- **A block has at most 16 shards.** A MinIO erasure set has 2 to 16 drives, and each drive holds
  one shard of every block. MinIO allows at most half of the drives of a set as parity. So MinIO
  uses 1 to 15 data shards and 1 to 8 parity shards, with no more parity than data: 64 shapes in
  all.
- **MinIO never needs the Leopard codecs.** They serve shapes of more than 256 shards, which no
  matrix codec reaches, and callers that ask for one by name.
- **Rebuilds count too.** A GET that misses drives rebuilds the lost data shards of every block,
  and a heal rebuilds every lost shard. A rebuild multiplies the remaining shards, as many as there
  are data shards, into one output per lost shard. Its matrix differs for every pattern of lost
  shards.
