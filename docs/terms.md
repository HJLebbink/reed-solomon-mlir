# Terms

The documents of this repository use these terms.

| Term            | Meaning                                                                                                   |
| --------------- | --------------------------------------------------------------------------------------------------------- |
| shard           | one of the equal parts of a block                                                                         |
| data shard      | a shard that holds part of the data                                                                       |
| parity shard    | a shard that holds the extra bytes that rebuild lost shards                                               |
| shape           | the count of input shards and output shards of one multiply, such as 12x4                                 |
| target          | one instruction set, such as AVX-512 with GFNI or NEON                                                    |
| kernel          | the generated loop of one shape on one target                                                             |
| family          | one way to multiply: by table, by coefficient bit, or the Leopard butterfly                               |
| knob            | a parameter of the MLIR loop that the generator fills in, such as the count of data vectors per loop pass |
| variant         | one kernel of a shape and target, with one value for each knob                                            |
| lower           | turn MLIR into machine code                                                                               |
| dispatch table  | the list in the Go package that names the kernel of each shape for one set of CPUs                        |
| row             | one entry of a dispatch table: one shape and one kernel                                                   |
| row (network)   | in a coefficient-bit network, one row of the coding matrix: the inputs whose coefficient one output reads |
| portable kernel | the multiply of `go/` in plain Go, which runs every call that has no generated kernel                     |
| upstream        | the Go package `github.com/klauspost/reedsolomon` of Klaus Post, whose API `go/` offers                   |
| avo             | the Go library that wrote the hand-made kernels of the upstream package                                   |
| MLIR            | an intermediate language of the LLVM compiler project                                                     |
| GF(2^8)         | an arithmetic on bytes in which addition is XOR; the coding matrix multiplies in it                       |
