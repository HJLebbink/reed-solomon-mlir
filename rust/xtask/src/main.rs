//! The developer commands of this workspace, run as `cargo xtask <command>` from `rust/`.
//!
//! `lower` writes the machine code of the kernels of the mlir directory into the Go assembly of the
//! reedsolomon package, the way the Go tool of this repository does: the GF(2^8) kernels of the table
//! and coefficient-bit families and the Leopard kernels of the butterflies and the multiplies of a
//! codec. `test` names a package with `--out` and runs the checks of that package, or runs the checks
//! of this workspace when it names none. `vectors` rewrites the vector file from the Go package at
//! the commit the file records, and `bench` times the package of `--out` against the tree of
//! `--base`, or against a copy of the Go package of Klaus Post when `--base` says `upstream`.
//!
//! The exit status is 0 when the command ran, 1 when a step of it failed and 2 when the command line
//! itself was wrong.

use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use clap::{Arg, ArgAction, ArgMatches, Command as ClapCommand};

mod asm;
mod bench;
mod cbit;
mod cli;
mod extract;
mod gf;
mod graph;
mod kernels;
mod leo;
mod lower;
mod netfile;
mod search;
mod searchnet;
mod test;
mod tools;
mod work;
mod xor;

use bench::BenchCmd;
use cli::{Color, Out};
use graph::GraphCmd;
use lower::{LowerCmd, Paths};
use search::{
    json_parse, Json, SearchCleanCmd, SearchGenCmd, SearchPickCmd, DEFAULT_SEARCH_SHAPES,
    SEARCH_DEFAULT_KEEP, SEARCH_DEFAULT_KEEP_TEXT,
};
use searchnet::SearchNetCmd;
use test::TestCmd;
use work::WorkDir;

/// The name of the Go test that writes the vector file.
const WRITE_VECTORS_TEST: &str = "TestWriteRSVectors";

/// The flag of that Go test that names the file it writes, given after the `--args` that ends the
/// arguments of the go command itself.
const WRITE_VECTORS_FLAG: &str = "-rs-vectors";

/// The vector file, relative to the root of the repository.
const VECTOR_FILE: &str = "rust/reedsolomon/testdata/vectors.bin";

/// The Go test that writes the vector file, relative to the root of the repository. The test lives
/// beside the file it writes, in the testdata directory of the Rust crate, which no build of this
/// repository compiles. The command copies the test into the copy of the package it runs, so the
/// package holds no file of this repository.
const VECTOR_WRITER: &str = "rust/reedsolomon/testdata/rs_vectors_test.go";

/// The Go package that computes the vectors, named the way the go command names a module.
const VECTORS_MODULE: &str = "github.com/klauspost/reedsolomon";

/// The commit of that package the vector file records. Every byte of the file is what the encode and
/// reconstruct code of that commit computed with the tables it multiplies with, so the file answers
/// for one commit and for no other. The command asks the go command for this commit, which reports
/// the directory of the download, and the copy it runs the writer in comes from that directory.
const VECTORS_COMMIT: &str = "25e5c5227103dc948f3e1888a8c9d62be1bafd1e";

/// The detail of the help of the vectors command, beside its summary.
const VECTORS_DETAIL: &str = "\
The file is the output of one commit of the Go package github.com/klauspost/reedsolomon, and
the tool pins that commit. Without --package the go command downloads the commit and reports
the directory of the download. The command copies that directory into the work directory,
makes the copy writable, adds rust/reedsolomon/testdata/rs_vectors_test.go of this repository,
which holds the test that writes the file, and runs that test in the copy. --package names a
local copy of the package at the same commit, which a machine without network uses; the command
copies that directory the same way and writes nothing into it. The work directory of the run
goes away again when the run is done.";

/// The detail of the help of the lower command, beside its summary.
const LOWER_DETAIL: &str = "\
mlir-opt, mlir-translate, opt and llc turn each kernel into a listing, llvm-mc
assembles its body and its constant pool, and the bytes go into byte-holding lines of
the assembly file of its target, each commented with the instruction it holds. The glue
of the kernel, which loads the Go arguments into the registers of the calling convention
of the target, is written into the same file, and its declaration into the Go file of it.
Two runs write the same bytes.";

/// The detail of the help of the test command, beside its summary.
const TEST_DETAIL: &str = "\
With --out the steps run in this order:
  gofmt of every tracked Go file of the package
  go vet ./... of the package for amd64 and for arm64
  go test -count=1 -short ./... of the package
  the same with -tags noasm and with -tags nopshufb
  lower -check
The first step that fails ends the run, and its command line is printed in red.
Without --out the command runs the checks of this workspace instead: cargo fmt
--check, cargo clippy -- -D warnings, cargo test, and the line of the vector file.";

/// The detail of the help of the bench command, beside its summary.
const BENCH_DETAIL: &str = "\
Both trees get a test binary of their own, built with go test -c, and the two
binaries then run alternately, base and this, base and this, count times each, one
iteration of -test.count per run. The table gives the median MB/s of the runs of
every benchmark beside the smallest and the largest run of it, of both trees, so that
a run that stands out stays visible. A benchmark that reports no MB/s is left out.
--cpu pins every run to one core, which is what a difference under 3 percent needs
before it means anything.

--base upstream times the package of --out against the Go package of Klaus Post
rather than against another tree. The command copies that package the same way the
vectors command does, at the commit the tool pins, into the work directory, adds
go/block_test.go and go/api_bench_test.go of this repository, which hold
BenchmarkBlock, BenchmarkReconstruct and BenchmarkAPI and call nothing but the API
the two packages share, and builds the test binary of the copy. --package names a
local copy of that package at the same commit, which is what a machine without
network uses; the command copies that directory the same way and writes nothing into
it. The table names the two columns upstream and go/ in this mode.";

/// The detail of the help of the search command, beside its summary.
const SEARCH_DETAIL: &str = "\
The search has four parts, so that the timing of a machine needs nothing but Go. gen
lowers every variant of an architecture, models its block loop with llvm-mca, and writes
the kept ones and a table of them under a build tag of their own. The test and the
benchmark that run them are a committed file of the package, and they time each variant
against the kernel the package runs today. go test of the package then times them on the
machine at hand, and pick reads the
benchmark output and writes the winner per shape into tuned.json at the root of the
repository. clean takes the generated files away again. net searches for the XOR network
of a shape of the coefficient-bit family and writes the file of the nets directory that
holds it, which is the network a kernel of that shape is then built from. The seed of net
decides every choice the search makes, so the same seed writes the same file on every
machine. Run cargo xtask lower after a run of net. The drawing of the same network as a
Graphviz document is the graph command.";

fn main() {
    let args = take_go_style_flags(env::args().collect());
    let color = Color::of(cli::color_flag(&args));
    let matches = command(color.clap()).try_get_matches_from(&args);
    let x = Out::new(color);
    let matches = match matches {
        Ok(m) => m,
        Err(e) => {
            // The command line itself is wrong, which is the one case that ends with status 2.
            e.exit();
        }
    };
    let dirs = Dirs::from_manifest();
    let code = match matches.subcommand() {
        Some(("lower", m)) => {
            let cmd = LowerCmd {
                paths: paths_of(m),
                check: m.get_flag("check"),
                leo: m.get_flag("leo"),
            };
            let extra = rest(m);
            if !extra.is_empty() {
                x.fail(&format!(
                    "lower: lower takes no arguments, not {}",
                    extra.join(" ")
                ));
                1
            } else {
                code_of(&x, "lower", cmd.run(&x))
            }
        }
        Some(("test", m)) => {
            let extra = rest(m);
            let paths = paths_of(m);
            if !extra.is_empty() {
                x.fail(&format!(
                    "test: test takes no arguments, not {}",
                    extra.join(" ")
                ));
                1
            } else if paths.out.is_empty() {
                // With no package named the command checks this workspace, which is what it has
                // always checked.
                run_test(&dirs)
            } else {
                code_of(
                    &x,
                    "test",
                    TestCmd {
                        paths,
                        full: m.get_flag("full"),
                    }
                    .run(&x),
                )
            }
        }
        Some(("vectors", m)) => {
            let extra = rest(m);
            if !extra.is_empty() {
                x.fail(&format!(
                    "vectors: vectors takes no arguments, not {}",
                    extra.join(" ")
                ));
                1
            } else {
                run_vectors(
                    &x,
                    &dirs,
                    m.get_one::<String>("package")
                        .cloned()
                        .unwrap_or_default()
                        .as_str(),
                    m.get_one::<String>("work")
                        .cloned()
                        .unwrap_or_default()
                        .as_str(),
                )
            }
        }
        Some(("bench", m)) => {
            let extra = rest(m);
            if !extra.is_empty() {
                x.fail(&format!(
                    "bench: bench takes no arguments, not {}",
                    extra.join(" ")
                ));
                1
            } else {
                let mut cmd = BenchCmd {
                    base: m.get_one("base").cloned().unwrap_or_default(),
                    out: m.get_one("out").cloned().unwrap_or_default(),
                    package: m.get_one("package").cloned().unwrap_or_default(),
                    work: m.get_one("work").cloned().unwrap_or_default(),
                    filter: m
                        .get_one("filter")
                        .cloned()
                        .unwrap_or_else(|| bench::DEFAULT_FILTER.to_string()),
                    count: *m.get_one::<i64>("count").unwrap_or(&bench::DEFAULT_COUNT),
                    cpu: *m.get_one::<i32>("cpu").unwrap_or(&bench::DEFAULT_CPU),
                    tags: m.get_one("tags").cloned().unwrap_or_default(),
                };
                code_of(&x, "bench", cmd.run(&x))
            }
        }
        Some(("search", m)) => match m.subcommand() {
            Some(("net", nm)) => {
                let extra = rest(nm);
                if !extra.is_empty() {
                    x.fail(&format!(
                        "search net: search net takes no arguments, not {}",
                        extra.join(" ")
                    ));
                    1
                } else {
                    let mut cmd = SearchNetCmd {
                        paths: Paths::default(),
                        shapes: nm.get_one("shape").cloned().unwrap_or_default(),
                        xor: nm.get_one("xor").cloned().unwrap_or_default(),
                        rounds: *nm
                            .get_one::<i64>("rounds")
                            .unwrap_or(&searchnet::DEFAULT_ROUNDS),
                        seed: *nm
                            .get_one::<i64>("seed")
                            .unwrap_or(&searchnet::DEFAULT_SEED),
                        force: nm.get_flag("force"),
                    };
                    code_of(&x, "search net", cmd.run(&x))
                }
            }
            Some(("gen", nm)) => {
                let extra = rest(nm);
                if !extra.is_empty() {
                    x.fail(&format!(
                        "search gen: gen takes no arguments, not {}",
                        extra.join(" ")
                    ));
                    1
                } else {
                    let cmd = SearchGenCmd {
                        paths: paths_of(nm),
                        arch: nm.get_one("arch").cloned().unwrap_or_default(),
                        mca_cpu: nm.get_one("mca-cpu").cloned().unwrap_or_default(),
                        shapes: nm
                            .get_one("shapes")
                            .cloned()
                            .unwrap_or_else(|| DEFAULT_SEARCH_SHAPES.to_string()),
                        keep: *nm.get_one::<i64>("keep").unwrap_or(&SEARCH_DEFAULT_KEEP),
                    };
                    code_of(&x, "search gen", cmd.run(&x))
                }
            }
            Some(("pick", nm)) => {
                let cmd = SearchPickCmd {
                    cpus: nm
                        .get_many("cpu")
                        .map(|it| it.cloned().collect())
                        .unwrap_or_default(),
                };
                let args = rest(nm);
                code_of(&x, "search pick", cmd.run(&x, &args))
            }
            Some(("clean", nm)) => {
                let extra = rest(nm);
                if !extra.is_empty() {
                    x.fail(&format!(
                        "search clean: clean takes no arguments, not {}",
                        extra.join(" ")
                    ));
                    1
                } else {
                    let cmd = SearchCleanCmd {
                        out: nm.get_one("out").cloned().unwrap_or_default(),
                    };
                    code_of(&x, "search clean", cmd.run(&x))
                }
            }
            _ => {
                let mut c = command(color.clap());
                if let Some(search) = c.find_subcommand_mut("search") {
                    let _ = search.print_help();
                }
                x.fail("search needs the name of a part");
                2
            }
        },
        Some(("graph", m)) => {
            let extra = rest(m);
            if !extra.is_empty() {
                x.fail(&format!(
                    "graph: unexpected argument {:?}",
                    extra.first().unwrap_or(&String::new())
                ));
                1
            } else {
                let cmd = GraphCmd {
                    shape: m.get_one("shape").cloned().unwrap_or_default(),
                    beta: *m.get_one::<i64>("beta").unwrap_or(&2),
                    xor: m.get_one("xor").cloned().unwrap_or_default(),
                    reuse: m.get_one("reuse").cloned().unwrap_or_default(),
                    dir: m.get_one("dir").cloned().unwrap_or_default(),
                };
                code_of(&x, "graph", cmd.run(&x))
            }
        }
        _ => {
            let _ = command(color.clap()).print_help();
            0
        }
    };
    let _ = std::io::stdout().flush();
    if code != 0 {
        std::process::exit(code);
    }
}

/// The arguments the line left over for a command that takes none of them, which every command of the
/// tool reports and none of them runs.
fn rest(m: &ArgMatches) -> Vec<String> {
    m.get_many("args")
        .map(|it| it.cloned().collect())
        .unwrap_or_default()
}

/// The places a command of the tool looks in, as its flags name them.
fn paths_of(m: &ArgMatches) -> Paths {
    Paths {
        llvm: m.get_one("llvm").cloned().unwrap_or_default(),
        mlir: m.get_one("mlir").cloned().unwrap_or_default(),
        out: m.get_one("out").cloned().unwrap_or_default(),
        nets: m.get_one("nets").cloned().unwrap_or_default(),
        work: m.get_one("work").cloned().unwrap_or_default(),
    }
}

/// The code the tool ends with after a command ran: 0 when it finished, 1 after the line that says
/// what it failed on, named by `label` the way its own complaints name it.
fn code_of(x: &Out, label: &str, ran: Result<(), String>) -> i32 {
    match ran {
        Ok(()) => 0,
        Err(e) => {
            x.fail(&format!("{label}: {e}"));
            1
        }
    }
}

/// The command line of the tool, with the same command names and flags as the Go tool. The colors of
/// its own help and of its complaints are those the `--color` flag names.
fn command(color: clap::ColorChoice) -> ClapCommand {
    ClapCommand::new("xtask")
        .about("xtask: the developer tool of the GF(2^8) kernels of this repository")
        .version(env!("CARGO_PKG_VERSION"))
        .color(color)
        .arg(color_arg())
        .subcommand(
            ClapCommand::new("lower")
                .about("lower the MLIR kernels of the table, coefficient-bit and Leopard families of amd64 and arm64 into the Go assembly of the package")
                .after_help(format!(
                    "{LOWER_DETAIL}\n\nThe command lowers the families that write galois_gf256_amd64.s and\ngalois_gf256_amd64.go, which are gfni512, gfni256 and avx2, the families\nthat write galois_gf256_arm64.s and galois_gf256_arm64.go, which are neon and\nneonnosha3, the coefficient-bit families that write the galois_gf256cbit\nfiles of both architectures, and the Leopard family that writes the\ngalois_leo files of both architectures. Each architecture also gets the file of\nthe kernel pair tables of the grid, written from the tables of its targets:\ngalois_gf256_dispatch_small_amd64.go and galois_gf256_dispatch_small_arm64.go."
                ))
                .args(path_args())
                .arg(
                    Arg::new("check")
                        .long("check")
                        .action(ArgAction::SetTrue)
                        .help("lower into the work directory and fail, naming each file that differs, when the committed files are not what this lowering writes"),
                )
                .arg(
                    Arg::new("leo")
                        .long("leo")
                        .action(ArgAction::SetTrue)
                        .help("lower the kernels of the Leopard family only, into the pair of generated files of each architecture"),
                )
                .arg(leftover_args()),
        )
        .subcommand(
            ClapCommand::new("test")
                .about("run the checks of the package, stopping at the first failure")
                .after_help(TEST_DETAIL)
                .args(path_args())
                .arg(
                    Arg::new("full")
                        .long("full")
                        .action(ArgAction::SetTrue)
                        .help("run the whole test suite, dropping -short from the steps that test the package"),
                )
                .arg(leftover_args()),
        )
        .subcommand(
            ClapCommand::new("vectors")
                .about("rewrite the vector file by running the Go test that writes it, in a copy of the Go package at the commit the file records")
                .after_help(VECTORS_DETAIL)
                .arg(
                    Arg::new("package")
                        .long("package")
                        .value_name("dir")
                        .help("a local copy of the Go package at the pinned commit, for a machine without network (default: the go command downloads that commit)"),
                )
                .arg(work_arg())
                .arg(leftover_args()),
        )
        .subcommand(
            ClapCommand::new("bench")
                .about("time this tree against a base tree, or against the upstream package, alternating the runs of both")
                .after_help(BENCH_DETAIL)
                .allow_negative_numbers(true)
                .arg(
                    Arg::new("base")
                        .long("base")
                        .value_name("dir")
                        .help("the tree to time against, or \"upstream\" for the Go package of Klaus Post at the commit the tool pins (required)"),
                )
                .arg(
                    Arg::new("package")
                        .long("package")
                        .value_name("dir")
                        .help("a local copy of the upstream package at the pinned commit, for a machine without network (default: the go command downloads that commit; only --base upstream reads this flag)"),
                )
                .arg(
                    Arg::new("out")
                        .long("out")
                        .value_name("dir")
                        .help("the directory of the package to time (default: the go directory of this repository)"),
                )
                .arg(
                    Arg::new("filter")
                        .long("filter")
                        .value_name("regexp")
                        .default_value(bench::DEFAULT_FILTER)
                        .help("the benchmarks to run, passed to -test.bench; with --cpu on Windows keep it to letters, digits, /, . and _"),
                )
                .arg(
                    Arg::new("count")
                        .long("count")
                        .value_name("n")
                        .value_parser(clap::value_parser!(i64))
                        .help("the runs of each tree (default 5)"),
                )
                .arg(
                    Arg::new("cpu")
                        .long("cpu")
                        .value_name("n")
                        .value_parser(clap::value_parser!(i32))
                        .help("pin every run to core n, with start /affinity on Windows and taskset on Linux (default: no pinning)"),
                )
                .arg(
                    Arg::new("tags")
                        .long("tags")
                        .value_name("list")
                        .help("the build tags of both trees, as go test -tags takes them (default: none)"),
                )
                .arg(work_arg())
                .arg(leftover_args()),
        )
        .subcommand(
            ClapCommand::new("search")
                .about("find the fastest kernel variant per shape and record it per CPU")
                .after_help(SEARCH_DETAIL)
                .subcommand_required(true)
                .arg_required_else_help(true)
                .subcommand(
                    ClapCommand::new("net")
                        .about(SearchNetCmd::summary())
                        .after_help(SearchNetCmd::detail())
                        .arg(
                            Arg::new("shape")
                                .long("shape")
                                .value_name("list")
                                .default_value("")
                                .help("the shapes to search, named by their counts with the beta of the outputs behind a slash to tell two of them apart, for example 12x4/145 (default: every shape of the family)"),
                        )
                        .arg(
                            Arg::new("xor")
                                .long("xor")
                                .value_name("kind")
                                .default_value("")
                                .help("the kind of network to search, binary or ternary (default: each kind that a target of the shape has)"),
                        )
                        .arg(
                            Arg::new("rounds")
                                .long("rounds")
                                .value_name("n")
                                .value_parser(clap::value_parser!(i64))
                                .help("starts of the greedy per shape, each of which is destroyed and rebuilt a number of times (default 200)"),
                        )
                        .arg(
                            Arg::new("seed")
                                .long("seed")
                                .value_name("n")
                                .value_parser(clap::value_parser!(i64))
                                .help("the seed of the random source of the search, which fixes every choice it makes (default 20261129)"),
                        )
                        .arg(
                            Arg::new("force")
                                .long("force")
                                .action(ArgAction::SetTrue)
                                .help("write the file of a shape even when its network is no cheaper than the greedy pass or than the file it replaces"),
                        )
                        .arg(leftover_args()),
                )
                .subcommand(
                    ClapCommand::new("gen")
                        .about(SearchGenCmd::summary())
                        .after_help(SearchGenCmd::detail())
                        .args(path_args())
                        .arg(
                            Arg::new("arch")
                                .long("arch")
                                .value_name("arch")
                                .default_value("")
                                .help("the architecture to enumerate, amd64 or arm64 (required)"),
                        )
                        .arg(
                            Arg::new("mca-cpu")
                                .long("mca-cpu")
                                .value_name("cpu")
                                .default_value("")
                                .help("the CPU llvm-mca models the loops with, given to its -mcpu (default: the scheduling model of the target)"),
                        )
                        .arg(
                            Arg::new("shapes")
                                .long("shapes")
                                .value_name("list")
                                .default_value(DEFAULT_SEARCH_SHAPES)
                                .help("the shapes to search, as inputs x outputs, separated by commas"),
                        )
                        .arg(
                            Arg::new("keep")
                                .long("keep")
                                .value_name("n")
                                .value_parser(clap::value_parser!(i64))
                                .default_value(SEARCH_DEFAULT_KEEP_TEXT)
                                .help("the most variants kept per shape"),
                        )
                        .arg(leftover_args()),
                )
                .subcommand(
                    ClapCommand::new("pick")
                        .about(SearchPickCmd::summary())
                        .after_help(SearchPickCmd::detail())
                        .arg(
                            Arg::new("cpu")
                                .long("cpu")
                                .value_name("core=name")
                                .action(ArgAction::Append)
                                .help("the CPU the runs of core n belong to, by its scheduling model name, as 8=cortex-x925; repeat it for every core section of the file, and leave the core out for a file that holds none (required)"),
                        )
                        .arg(leftover_args()),
                )
                .subcommand(
                    ClapCommand::new("clean")
                        .about(SearchCleanCmd::summary())
                        .after_help(SearchCleanCmd::detail())
                        .arg(
                            Arg::new("out")
                                .long("out")
                                .value_name("dir")
                                .help("the directory of the reedsolomon package to work on (default: the package root)"),
                        )
                        .arg(leftover_args()),
                ),
        )
        .subcommand(
            ClapCommand::new("graph")
                .about(GraphCmd::summary())
                .after_help(GraphCmd::detail())
                .arg(
                    Arg::new("shape")
                        .long("shape")
                        .value_name("inputs x outputs")
                        .default_value("12x4")
                        .help("shape of the default encode matrix to draw, with the parity count of the family"),
                )
                .arg(
                    Arg::new("beta")
                        .long("beta")
                        .value_name("n")
                        .value_parser(clap::value_parser!(i64))
                        .default_value("2")
                        .help("the field element that every output folds its levels with"),
                )
                .arg(
                    Arg::new("xor")
                        .long("xor")
                        .value_name("kind")
                        .default_value("ternary")
                        .help("the network the full level draws: binary, or ternary for the targets with a ternary XOR"),
                )
                .arg(
                    Arg::new("reuse")
                        .long("reuse")
                        .value_name("list")
                        .default_value("none,naive,full")
                        .help("comma-separated sharing levels to write: none, naive, full"),
                )
                .arg(
                    Arg::new("dir")
                        .long("dir")
                        .value_name("path")
                        .default_value(".")
                        .help(r#"where to write the documents, or "-" for stdout with exactly one level"#),
                )
                .arg(leftover_args()),
        )
}

/// The flags of the places a command of the GF(2^8) tooling looks in: the LLVM tools, the MLIR
/// sources, the package the kernels go into, the networks of the coefficient-bit family, and the work
/// directory the files of the run are written into.
fn path_args() -> Vec<Arg> {
    vec![
        Arg::new("llvm")
            .long("llvm")
            .value_name("dir")
            .help("the directory of the LLVM and MLIR tools, with mlir-opt, mlir-translate, opt, llc, llvm-mc and llvm-objdump (default: the program of that name on PATH)"),
        Arg::new("out")
            .long("out")
            .value_name("dir")
            .help("the directory of the reedsolomon package to work on (default: the go directory of this repository)"),
        Arg::new("mlir")
            .long("mlir")
            .value_name("dir")
            .help("the directory of the MLIR sources (default: mlir in the root of this repository)"),
        Arg::new("nets")
            .long("nets")
            .value_name("dir")
            .help("the directory of the committed XOR networks of the coefficient-bit family (default: nets in the root of this repository)"),
        work_arg(),
    ]
}

/// The `--work` flag, shared by the commands that write the files of a run.
fn work_arg() -> Arg {
    Arg::new("work")
        .long("work")
        .value_name("dir")
        .help("the directory the files of the run are written into, which every run removes again when it is done (default: target/xtask under the rust directory of this repository)")
}

/// The `--color` flag of every command. The flag is the only source of the choice: `auto` colors the
/// output when the standard output is a terminal, `always` colors it wherever it goes, and `never`
/// leaves the text as it is.
fn color_arg() -> Arg {
    Arg::new("color")
        .long("color")
        .value_name("when")
        .default_value("auto")
        .value_parser(cli::COLOR_CHOICES)
        .global(true)
        .help("color the output: auto, always or never (default: auto, which colors a terminal)")
}

/// The positional arguments a command leaves over so that it can name them in a complaint of its own.
fn leftover_args() -> Arg {
    Arg::new("args")
        .num_args(0..)
        .action(ArgAction::Append)
        .value_name("argument")
        .hide(true)
}

/// Writes the flags of the Go tool the way its flag package reads them: `-out` names the same flag
/// as `--out`. Everything after the first `--` goes to the tool of a subcommand untouched.
fn take_go_style_flags(args: Vec<String>) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut trailing = false;
    for (i, arg) in args.iter().enumerate() {
        if !trailing {
            if arg == "--" {
                trailing = true;
            } else if i > 0 && arg.starts_with('-') && !arg.starts_with("--") && arg.len() > 2 {
                let name = arg.trim_start_matches('-');
                if name.starts_with(char::is_alphabetic) {
                    out.push(format!("--{name}"));
                    continue;
                }
            }
        }
        out.push(arg.clone());
    }
    out
}

/// Dirs holds the two directories a command runs in.
struct Dirs {
    /// The workspace root, which is where cargo runs.
    workspace: PathBuf,
    /// The root of this repository, which holds the Rust workspace, the kernel sources and the
    /// networks.
    repository: PathBuf,
}

impl Dirs {
    /// Finds the repository the way every other command of the tool finds it, with the directory that
    /// holds the workspace as the answer for a tree that is no repository.
    fn from_manifest() -> Self {
        let repository = lower::tool_root().unwrap_or_else(|_| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .and_then(Path::parent)
                .expect("the workspace sits in rust/ at the root of the repository")
                .to_path_buf()
        });
        Self {
            workspace: repository.join("rust"),
            repository,
        }
    }

    /// The vector file of the repository.
    fn vector_file(&self) -> PathBuf {
        self.repository.join(VECTOR_FILE)
    }

    /// The Go test that writes the vector file, beside that file in the testdata directory of the
    /// Rust crate.
    fn vector_writer(&self) -> PathBuf {
        self.repository.join(VECTOR_WRITER)
    }
}

/// Runs `cargo test`: the unit tests, the vector comparison against the file the Go package wrote,
/// and the property tests of the codec.
fn run_test(dirs: &Dirs) -> i32 {
    for (program, args) in [
        ("cargo", &["fmt", "--check", "--all"][..]),
        (
            "cargo",
            &["clippy", "--all-targets", "--", "-D", "warnings"][..],
        ),
    ] {
        let code = run(program, args, &dirs.workspace);
        if code != 0 {
            return code;
        }
    }
    report_vector_file(&dirs.vector_file());
    run("cargo", &["test", "--workspace"], &dirs.workspace)
}

/// Rewrites the vector file by running the Go test that writes it. The Go package computes the
/// vectors, so this is the only way to change the file, and the Rust tests then compare against what
/// Go computed. The command works on a copy of the package: the copy comes from `package` when the
/// flag names a directory, and from the pinned commit that the go command downloads when it names
/// none. The command copies the package into the work directory, makes the copy writable and adds the
/// test that lives beside the vector file in the testdata directory of the Rust crate. The name of
/// the vector file goes to that test behind the `--args` that ends the arguments of the go command.
fn run_vectors(x: &Out, dirs: &Dirs, package: &str, work: &str) -> i32 {
    if !package.is_empty() && !lower::is_package_root(package) {
        eprintln!(
            "xtask: {package} is no reedsolomon package: --package wants a copy of the Go \
             package at the commit the vector file records"
        );
        return 2;
    }
    let work = match WorkDir::of(work) {
        Ok(w) => w,
        Err(e) => {
            x.fail(&format!("vectors: {e}"));
            return 1;
        }
    };
    let run = work.dir("vectors");
    let source = if package.is_empty() {
        match download_package(&run) {
            Ok(dir) => dir,
            Err(e) => {
                x.fail(&format!("vectors: {e}"));
                return 1;
            }
        }
    } else {
        PathBuf::from(package)
    };
    let copy = run.join("pkg");
    if let Err(e) = copy_package(&source, &copy) {
        x.fail(&format!("vectors: {e}"));
        return 1;
    }
    let writer = dirs.vector_writer();
    let name = Path::new(VECTOR_WRITER)
        .file_name()
        .expect("the writer of the vectors is a file in a directory");
    if let Err(e) = fs::copy(&writer, copy.join(name)) {
        x.fail(&format!("vectors: {}: {e}", writer.display()));
        return 1;
    }
    x.step(&format!(
        "copy of {} in {}, with {}",
        source.display(),
        copy.display(),
        VECTOR_WRITER
    ));
    let program = "go";
    let flag = format!("{WRITE_VECTORS_FLAG}={}", dirs.vector_file().display());
    let args: Vec<&str> = vec![
        "test",
        "-run",
        WRITE_VECTORS_TEST,
        "-count=1",
        ".",
        "-args",
        flag.as_str(),
    ];
    println!("$ ({}) {program} {}", copy.display(), args.join(" "));
    let _ = std::io::stdout().flush();
    match Command::new(program)
        .args(&args)
        .current_dir(&copy)
        .stdin(Stdio::null())
        .status()
    {
        Ok(status) => {
            let code = status.code().unwrap_or(1);
            if code == 0 {
                report_vector_file(&dirs.vector_file());
            }
            code
        }
        Err(err) => {
            eprintln!("xtask: cannot run {program}: {err}");
            1
        }
    }
}

/// Asks the go command for the pinned commit of the package the vectors are the output of and returns
/// the directory of the download that its report names. The go command takes its cache, its proxy and
/// everything else from the configuration it keeps for itself, which is how a program started by name
/// is configured. The bench command copies that same commit for its upstream base.
pub(crate) fn download_package(run: &Path) -> Result<PathBuf, String> {
    let target = format!("{VECTORS_MODULE}@{VECTORS_COMMIT}");
    let args = ["mod", "download", "-json", target.as_str()];
    println!("$ ({}) go {}", run.display(), args.join(" "));
    let _ = std::io::stdout().flush();
    let out = Command::new("go")
        .args(args)
        .current_dir(run)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("go mod download {target}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "go mod download {target}: exit status {}, {}",
            out.status.code().unwrap_or(1),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    download_dir(&text).map_err(|e| format!("go mod download {target}: {e}"))
}

/// The directory of the download that the JSON report of `go mod download -json` names.
fn download_dir(text: &str) -> Result<PathBuf, String> {
    let Json::Object(fields) =
        json_parse(text).map_err(|e| format!("its report is no JSON ({e})"))?
    else {
        return Err("its report is no JSON object".to_string());
    };
    for (key, value) in fields {
        if key == "Dir" {
            if let Json::Str(dir) = value {
                return Ok(PathBuf::from(dir));
            }
        }
    }
    Err("its report names no directory".to_string())
}

/// Copies the package of `source` into `target`, which is the directory the command runs the writer
/// in. Every file of the copy is written anew instead of copied with its mode, because the download
/// directory of the go command holds its files read only and the copy has to hold writable ones.
fn copy_package(source: &Path, target: &Path) -> Result<(), String> {
    fs::create_dir_all(target).map_err(|e| format!("{}: {e}", target.display()))?;
    let entries = fs::read_dir(source).map_err(|e| format!("{}: {e}", source.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("{}: {e}", source.display()))?;
        let from = entry.path();
        let to = target.join(entry.file_name());
        if from.is_dir() {
            copy_package(&from, &to)?;
        } else {
            let bytes = fs::read(&from).map_err(|e| format!("{}: {e}", from.display()))?;
            fs::write(&to, bytes).map_err(|e| format!("{}: {e}", to.display()))?;
        }
    }
    Ok(())
}

/// Prints what the vector file holds, so that a run of `cargo xtask test` names the file it compared
/// against and how big it is.
fn report_vector_file(path: &PathBuf) {
    match fs::metadata(path) {
        Ok(meta) => println!("vectors: {} bytes at {}", meta.len(), path.display()),
        Err(err) => println!("vectors: {} cannot be read ({err})", path.display()),
    }
    let _ = std::io::stdout().flush();
}

/// Runs one external command in `dir` and returns its exit code.
fn run(program: &str, args: &[&str], dir: &PathBuf) -> i32 {
    println!("$ (workspace) {program} {}", args.join(" "));
    let _ = std::io::stdout().flush();
    match Command::new(program).args(args).current_dir(dir).status() {
        Ok(status) => status.code().unwrap_or(1),
        Err(err) => {
            eprintln!("xtask: cannot run {program}: {err}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Says that the directory of the download is the one the JSON report of the go command names,
    /// whether that path is written with slashes or with the escaped backslashes of a Windows report.
    /// A report that names no directory is a run that got nothing.
    #[test]
    fn the_directory_of_the_download_comes_from_the_report() {
        let report = "\
{
\t\"Path\": \"github.com/klauspost/reedsolomon\",
\t\"Version\": \"v1.14.3-0.20261103112318-25e5c5227103\",
\t\"Dir\": \"/home/henk/go/pkg/mod/github.com/klauspost/reedsolomon@v1.14.3-0.20261103112318-25e5c5227103\",
\t\"Origin\": {
\t\t\"VCS\": \"git\",
\t\t\"Hash\": \"25e5c5227103dc948f3e1888a8c9d62be1bafd1e\"
\t}
}
";
        assert_eq!(
            download_dir(report).expect("the report names a directory"),
            PathBuf::from(
                "/home/henk/go/pkg/mod/github.com/klauspost/reedsolomon@v1.14.3-0.20261103112318-\
                 25e5c5227103"
            )
        );
        let windows = "{\"Path\": \"github.com/klauspost/reedsolomon\", \
                       \"Dir\": \"C:\\\\go\\\\pkg\\\\mod\\\\github.com\\\\klauspost\\\\reedsolomon@v1.14.3\", \
                       \"Sum\": \"h1:aaa=\"}";
        assert_eq!(
            download_dir(windows).expect("the report names a directory of a Windows checkout"),
            PathBuf::from("C:\\go\\pkg\\mod\\github.com\\klauspost\\reedsolomon@v1.14.3")
        );
        assert!(
            download_dir("{\"Path\": \"github.com/klauspost/reedsolomon\"}").is_err(),
            "a report that names no directory names nothing"
        );
    }

    /// Says that the copy of a package holds every file of the directory it was made from, the nested
    /// ones too, and that a file the source holds read only comes out writable, which is what the
    /// download directory of the go command needs.
    #[test]
    fn the_copy_of_a_package_holds_writable_files() {
        let work = WorkDir::of_test();
        let source = work.dir("source");
        let target = work.dir("target");
        let nested = source.join("internal").join("gf8");
        fs::create_dir_all(&nested).expect("the directory of a run is writable");
        let root_file = source.join("go.mod");
        let nested_file = nested.join("mul.go");
        fs::write(&root_file, b"module github.com/klauspost/reedsolomon\n")
            .expect("the file of the package root is written");
        fs::write(&nested_file, b"package gf8\n").expect("the nested file is written");
        for file in [&root_file, &nested_file] {
            let mut perms = fs::metadata(file).expect("the file is there").permissions();
            perms.set_readonly(true);
            fs::set_permissions(file, perms).expect("the owner may make its own file read only");
        }

        let copy = target.join("pkg");
        copy_package(&source, &copy).expect("the copy of the package is written");
        assert_eq!(
            fs::read(copy.join("go.mod")).expect("the copy holds the file of the root"),
            b"module github.com/klauspost/reedsolomon\n"
        );
        assert_eq!(
            fs::read(copy.join("internal").join("gf8").join("mul.go"))
                .expect("the copy holds the nested file"),
            b"package gf8\n"
        );
        assert!(
            !fs::metadata(copy.join("go.mod"))
                .expect("the copy holds the file of the root")
                .permissions()
                .readonly(),
            "the copy of a read-only file is read only too"
        );
        assert!(
            !fs::metadata(copy.join("internal").join("gf8").join("mul.go"))
                .expect("the copy holds the nested file")
                .permissions()
                .readonly(),
            "the copy of a read-only nested file is read only too"
        );
        assert!(
            lower::is_package_root(&copy.to_string_lossy()),
            "the copy is no longer a reedsolomon package"
        );
    }
}
