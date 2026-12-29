# Code style

These rules apply to every file of the repository: the MLIR, the generated Go assembly, the Go
package, the Rust crate and `xtask`. Read them before you write code. Each rule names what holds
it: a check of `cargo xtask test`, a check of `cargo xtask lower`, or a review. The rules that the
code does not yet meet are listed at the end.

The requirements, in order of priority:

1. **The same bytes as upstream.** Every call writes the parity and the rebuilt shards that
   `github.com/klauspost/reedsolomon` writes.
2. **Speed on the MinIO block path** ([workload.md](workload.md)), then the most abstract form.
3. **Readable code**, and **one definition** of each step.

## 1. The checks

| Command, run from `rust/`      | Checks                                                                                                       |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------ |
| `cargo xtask test --out ../go` | gofmt, go vet, the short Go tests, the same tests under the tags `noasm` and `nopshufb`, and `lower --check` |
| `cargo xtask test`             | `cargo fmt --check`, `cargo clippy` and `cargo test` of the Rust workspace                                   |
| `cargo xtask lower --check`    | that every generated file matches its MLIR source                                                            |

A change passes all three before it is committed. [testing.md](testing.md) describes the tests.

## 2. MLIR

- **The kernel body is shared, and a target supplies hooks.** `mlir/body.mlir` holds the loop of a
  kernel. A target file, such as `mlir/avx2.mlir`, supplies the hooks that the body names
  (`@loadv`, `@storev`, `@coef`, `@mul`) and the types of one data vector and one coefficient.
  A new target writes the hooks and no copy of the body.
- **A knob is a parameter, not a copy.** Variants of one kernel differ in the values the
  generator fills in ([terms.md](terms.md)), never in a second file.
- **Use the most abstract form that measures equally fast:** `vector` and `arith` first. A target
  instruction goes into a hook, with a comment that says why the portable form is slower or
  missing.
- **A file opens with one paragraph** that says what it computes, and for a hook file, which hooks
  it supplies.

## 3. Generated files

- **Never edit a generated file by hand.** Change the MLIR or `xtask`, then run
  `cargo xtask lower`. `lower --check` fails on any difference.
- **A kernel stays inside its own code.** `cargo xtask lower` rejects a kernel that holds a
  relocation or a branch out of its code, that writes x28 on arm64, or that changes a register
  from x18 to x30 on arm64 without restoring it ([lowering.md](lowering.md)).
- **A refactor changes no instruction.** When only the shape of the MLIR or of `xtask` changes,
  `cargo xtask lower` writes the same bytes, and `git diff` shows no generated file.
- **A toolchain update gets its own commit**, which holds only the regenerated files, so the
  effect of the new LLVM release stands apart from every other change.
- **Commit a regenerated file together with the source change** that altered it.
- **Line endings.** `.gitattributes` keeps the MLIR, the Go files and the assembly in LF on every
  checkout.

## 4. Go

- **The API is upstream's.** `go/` offers the functions and types of upstream, so a program
  switches with one `replace` line.
- **gofmt lays out every file**, and go vet passes. `cargo xtask test --out ../go` runs both.
- **Every call has a portable path.** The tags `noasm` and `nopshufb` run the package without
  generated kernels, and the tests compare every row of every dispatch table with the portable
  kernel, byte by byte.

## 5. Rust

- **Layout.** `cargo fmt` lays out the code with the settings of `rust/.rustfmt.toml`.
- **Lints.** Clippy gives no warning.
- **Unsafe code stays in five modules.** The crate denies `unsafe_code`. `machine.rs`,
  `machine_leo.rs` and `machine_xor.rs` call the generated machine code, so those modules allow
  `unsafe_code`. `x86.rs` and `neon.rs` allow `unsafe_code` only on the modules of the generated files,
  which hold `global_asm!`. Every `unsafe` block carries a `// SAFETY:` comment that names the
  invariant its call rests on. The lint `clippy::undocumented_unsafe_blocks` fails the check when that
  comment is missing.
- **clap parses the whole command line of `xtask`.** No program scans `argv` by hand, takes a
  catch-all argument, checks a combination of flags by hand, or splits a list by hand.
- **No program reads or sets an environment variable.** A flag, a file or an argument carries
  every setting. [xtask.md](xtask.md) lists the exceptions.

## 6. Comments and names

- **Comments and doc strings follow ISO 24495-1** plain language: full sentences, short and in the
  active voice. A comment states what the code cannot: an invariant, a constraint, or a measured
  reason. It never tells the history of a bug.
- **Names say what a thing is**, in full words, with the words of [terms.md](terms.md).
- **A number that carries meaning has a name**, unless its meaning is plain from the line.

## 7. Tests

- **A test states the invariant it guards**, in its name or its doc comment.
- **A test compares bytes.** The record files hold what upstream answered, and the vector file of
  the Rust crate holds the same answers for both codecs.

## Where the code does not yet meet these rules

- No file pins the Rust release that builds the code: the repository has no `rust-toolchain.toml`.
  The `rust-version` of `rust/Cargo.toml` sets only the oldest release that may build the crate.
