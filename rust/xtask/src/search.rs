//! The gen, pick and clean parts of the search command: the fastest kernel variant per shape, found
//! on the machine at hand.
//!
//! The search has three parts, so that the timing of a machine needs nothing but Go.
//!
//! gen lowers every variant of an architecture: every setting of the two knobs of the body of every
//! shape, each with every scheduling model of the architecture. gen models the block loop of each
//! variant with llvm-mca and keeps the best variants per shape. gen writes the kept variants into
//! files of their own under the build tag gf256search. Those files hold the assembly of the kept
//! kernels, their Go declarations, and the table of them that the harness of the search reads.
//!
//! The harness is galois_gf256_search_test.go of the package in go/. The harness runs every variant
//! against the portable kernel, and times every variant beside the base of its shape. go test runs
//! that benchmark on the machine that is to be timed. pick reads the output of that run, takes the
//! median of the runs of every variant at each shard size, and prints the winner per shape. clean
//! takes the generated files away again.
//!
//! gen keeps the fastest modeled variant of every setting of the two knobs of every target of a
//! shape, whatever the model says. A machine therefore times every setting of a shape, and not only
//! the settings that the model of its target ranks near the best. The margin and the keep of the
//! command line decide the variants beside the fastest of a setting.
//!
//! The base of a shape is the kernel that the dispatch of go/ chose for that shape on the machine
//! that ran the benchmark. Where no dispatch table holds a row of the shape, the base is the
//! portable kernel. A variant wins a shape only by beating the code that go/ runs there today. A
//! variant wins only if the median of its runs at the largest shard size beats the median of every
//! other variant of the shape at that size. The smallest run of the variant must also beat the
//! median of the base. Otherwise the base keeps the shape.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use regex::Regex;

use crate::bench::{
    BenchRun, BenchStat, bench_stats, parse_bench_output, plural, print_rows, stat_cells,
};
use crate::cbit::{CBIT_FAMILIES, CbitNet, cbit_kernel, cbit_kernel_names, cbit_search_net};
use crate::cli::Out;
use crate::extract::{is_backward, label_definition, listing_function, trim_left, trim_right};
use crate::kernels::{
    CORTEX_A725, Hoist, KERNEL_TARGETS, Kernel, Knob, Target, ZNVER4, knob_h, ranked_knobs,
    table_kernels,
};
use crate::lower::{
    ASM_HEAD, BUILD_LINE, GO_HEAD, Lowering, Paths, default_root, file_head, par_each,
};
use crate::netfile::parse_shape_name;
use crate::tools::{Llvm, split_lines};
use crate::work::WorkDir;

/// The build tag of every generated search file: a normal build of the package never sees them.
const SEARCH_TAG: &str = "gf256search";

/// The command that writes the generated files, in the line Go's tools look for.
const SEARCH_GENERATOR: &str = "xtask search gen of github.com/HJLebbink/reed-solomon-mlir";

/// The benchmark of the generated test file, which the run script of a machine filters on.
const SEARCH_BENCHMARK: &str = "BenchmarkGF256Search";

/// The benchmark of the generated test file times the same variants at two sizes. The first size is
/// the short call, the second the shard that a block of the shape's own layout gives every shard. The
/// lines of that benchmark name the same shape, the same variant and one byte count each. pick reads
/// those lines the way pick reads the lines of the benchmark above. A file of either benchmark, or of
/// both, is a file of runs of the search.
const SEARCH_BLOCK_BENCHMARK: &str = "BenchmarkGF256SearchBlock";

/// The front of the name of every generated file of an architecture.
const SEARCH_STEM: &str = "galois_gf256search_";

/// The variant name of the base of a shape: the code that the package runs for that shape beside the
/// variants of the search. The harness of the search takes the base from the dispatch table that the
/// machine running the benchmark chooses. A variant therefore wins a shape only by beating the code
/// that go/ runs there today.
const SEARCH_BASE: &str = "base";

/// The number of iterations llvm-mca runs a loop for, enough of them that the fill and the drain of
/// the pipeline are a small part of the total.
const SEARCH_ITERATIONS: usize = 20;

/// The gap to the best modeled cycles of a shape a variant may still have and be kept, as a share of
/// the best: 10 percent.
const SEARCH_MARGIN: f64 = 0.10;

/// The most variants of one shape gen keeps when `--keep` names none.
pub(crate) const SEARCH_DEFAULT_KEEP: i64 = 8;

/// The same number as the text the `--keep` flag of the command line shows as its default. A test
/// checks that the two agree, so that the flag and the search cannot drift apart.
pub(crate) const SEARCH_DEFAULT_KEEP_TEXT: &str = "8";

/// The span of one input the modeled cycles of a variant are counted for: the cycles one block
/// iteration costs, per 64 bytes of each input that iteration covers.
const MEASURE_BYTES: f64 = 64.0;

/// The shapes of two common storage layouts: the 8 drive layout with its 4 data shards and 4 parity
/// shards, and the 16 drive layout with 12 and 4.
pub(crate) const DEFAULT_SEARCH_SHAPES: [&str; 2] = ["4x4", "12x4"];

/// The most inputs a shape of the search may have, and the most outputs it may have, which are the
/// widest shape the kernels of this repository are written for.
const SEARCH_MAX_INPUTS: i32 = 20;
const SEARCH_MAX_OUTPUTS: i32 = 10;

/// One scheduling model of an architecture: the name opt, llc and llvm-mca are given, plus the short
/// name a variant of the search carries. That short name holds no character a benchmark filter may
/// not. The table of the lower command names the pinned model of a row with the same type. The short
/// name of a variant of the search is therefore the short name a pinned kernel of that model carries.
pub(crate) type SearchModel = crate::kernels::Model;

/// The scheduling models of amd64: the CPUs the kernels of this package are timed on.
static AMD64_MODELS: &[SearchModel] = &[
    SearchModel {
        mcpu: "sapphirerapids",
        short: "spr",
    },
    ZNVER4,
];

/// The scheduling models of arm64. The last of them is the core the NEON kernels without SHA3 are
/// lowered for.
static ARM64_MODELS: &[SearchModel] = &[
    SearchModel {
        mcpu: "cortex-x925",
        short: "x925",
    },
    CORTEX_A725,
    SearchModel {
        mcpu: "neoverse-v2",
        short: "nv2",
    },
    SearchModel {
        mcpu: "neoverse-n1",
        short: "n1",
    },
];

/// The architectures the search enumerates, in the order the help names them.
const SEARCH_ARCHS: [&str; 2] = ["amd64", "arm64"];

/// The scheduling models of an architecture, and the empty slice for an architecture the search does
/// not enumerate.
pub(crate) fn search_models(goarch: &str) -> &'static [SearchModel] {
    match goarch {
        "amd64" => AMD64_MODELS,
        "arm64" => ARM64_MODELS,
        _ => &[],
    }
}

/// The targets of an architecture: every file of the MLIR directory whose kernels run on it.
fn search_targets(goarch: &str) -> Vec<&'static Target> {
    KERNEL_TARGETS
        .iter()
        .copied()
        .filter(|t| t.goarch == goarch)
        .collect()
}

/// One shape of the matrix multiply: its inputs and its outputs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct ShapeDim {
    pub inputs: i32,
    pub outputs: i32,
}

/// One name of the `--shapes` list of gen: the shape to enumerate, and the setting of the two knobs that
/// the name narrowed that shape to. `None` enumerates every setting that `search_knobs` allows for the
/// shape and lets the model of the shape keep the variants of those settings.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct SearchShape {
    pub shape: ShapeDim,
    pub setting: Option<Knob>,
}

/// The shape the way the table and the benchmark name it: 12x4.
fn shape_text(sh: ShapeDim) -> String {
    format!("{}x{}", sh.inputs, sh.outputs)
}

/// The setting of the two knobs of a name of the search, written behind the shape. The text is the one
/// that a variant of the search and a pinned kernel of the table carry. u1h is one data vector of one
/// input per pass of the block loop, with the coefficients read before the block loop. u2p is two of
/// them, with the coefficients the registers reach read before the block loop and the rest read inside
/// the block loop. u2l is two of them, with every read inside the block loop.
fn parse_knob(text: &str) -> Option<Knob> {
    let vectors = text.strip_prefix('u')?;
    let hoist = match vectors.as_bytes().last()? {
        b'h' => Hoist::All,
        b'p' => Hoist::Fit,
        b'l' => Hoist::None,
        _ => return None,
    };
    let vectors: i32 = vectors[..vectors.len() - 1].parse().ok()?;
    let kn = knob_h(vectors, hoist);
    (kn.impl_() == text).then_some(kn)
}

/// The shape and the setting of the two knobs of a name that ends in one of them, as 12x4/u1l. A name
/// that names no setting is the shape name alone, which the caller reads as `None`.
fn parse_shape_setting(name: &str) -> Option<(ShapeDim, Knob)> {
    let (head, tail) = name.rsplit_once('/')?;
    let kn = parse_knob(tail)?;
    let (inputs, outputs) = parse_shape_name(head)?;
    Some((ShapeDim { inputs, outputs }, kn))
}

/// Reads the `--shapes` list of gen, the shapes to search, as 4x4,12x4. A shape may name the setting of
/// the two knobs behind a slash, as 4x4/u1h, which narrows the enumeration of that shape to one
/// setting.
fn parse_shapes<S: AsRef<str>>(list: &[S]) -> Result<Vec<SearchShape>, String> {
    let names: Vec<&str> = list.iter().map(|n| n.as_ref()).collect();
    if names.is_empty() {
        return Err("--shapes names no shape".to_string());
    }
    let mut shapes: Vec<SearchShape> = Vec::with_capacity(names.len());
    for name in &names {
        let (sh, setting) = match parse_shape_setting(name) {
            Some(pair) => (pair.0, Some(pair.1)),
            None => {
                let (inputs, outputs) = parse_shape_name(name).ok_or_else(|| {
                    format!(
                        "--shapes wants inputs and outputs of the multiply, as {}, \
                         and the setting of the two knobs behind a slash, as 12x4/u1l, not {name:?}",
                        DEFAULT_SEARCH_SHAPES.join(",")
                    )
                })?;
                (ShapeDim { inputs, outputs }, None)
            }
        };
        if sh.inputs < 1 || sh.outputs < 1 {
            return Err(format!(
                "shape {name}: a multiply of no input or no output is no kernel"
            ));
        }
        if sh.inputs > SEARCH_MAX_INPUTS || sh.outputs > SEARCH_MAX_OUTPUTS {
            return Err(format!(
                "shape {name}: the search enumerates shapes of at most {SEARCH_MAX_INPUTS} \
                 inputs and {SEARCH_MAX_OUTPUTS} outputs"
            ));
        }
        if let Some(other) = shapes.iter().find(|o| o.shape == sh) {
            if other.setting != setting {
                return Err(format!(
                    "{name}: the search enumerates a shape once, so name the setting of {} with one \
                     name",
                    shape_text(sh)
                ));
            }
            continue; // the same name twice, which enumerates the shape once
        }
        shapes.push(SearchShape { shape: sh, setting });
    }
    Ok(shapes)
}

/// One kernel variant of the search. The struct holds the kernel gen lowers for the variant and the
/// name the table and the benchmark give the variant. The struct holds what became of the variant
/// once llvm-mca modeled the loop of the variant. `k` is the kernel of a variant that went through
/// the enumeration; the numbers of a run of the model that a variant never reached are 0.
pub(crate) struct Variant {
    pub k: Option<Kernel>,
    pub model: &'static SearchModel,
    pub shape: ShapeDim,
    /// The variant of the table: the name of the target, the two knobs and the scheduling model, as
    /// neon_u2l_x925.
    pub name: String,
    /// The target and the setting of the two knobs of the variant, as neon_u2l: the name of the target
    /// beside the setting of its own `search_knobs` list. The two name the machine code of the variant
    /// on its own. The scheduling model of a variant is no part of the two. The variants of one setting
    /// of one target form the group of the keep of the model. The variant of a search that names no
    /// target holds the empty text and stands in the group of the empty text with the other variants of
    /// that search.
    pub setting: String,
    /// The count of instructions of the block loop and the modeled cycles of one pass through it,
    /// per 64 bytes of each input.
    pub insns: usize,
    pub cycles: f64,
    /// One of the variants the search writes.
    pub kept: bool,
    /// Why the variant is not one of the kept ones, when it is not.
    pub drop: String,
    /// The machine code of the kernel and its glue, and the Go declaration of the glue, as the
    /// lowering wrote them.
    pub s: String,
    pub decl: String,
    /// Whether the variant is of the coefficient-bit family, whose kernel reads no matrix argument
    /// because the coefficients of the default encode matrix of its shape stand in its levels. The
    /// name of such a variant names the beta beside the target, which is what tells the two families
    /// apart in the table of the search.
    pub cbit: bool,
}

/// Reports whether the name of a variant of the search is that of the coefficient-bit family. The
/// second part of the name of a variant of the table is the U knob. The second part of the name of a
/// variant of the family names the beta the levels of the network of that variant were built for.
fn is_cbit_name(name: &str) -> bool {
    name.split('_')
        .nth(1)
        .is_some_and(|part| part.starts_with("cbit"))
}

/// One grid of the search: the variants `enumerate` built, and the coefficient-bit shapes it could not
/// build, each with the reason the gen part prints beside the table.
pub(crate) struct Grid {
    pub variants: Vec<Variant>,
    pub skipped: Vec<String>,
}

/// Every variant of an architecture: every target file of it, every setting of the two knobs each of
/// them allows for the shapes, and every scheduling model of the architecture. The order is that of the
/// shapes, the targets, the models and the knobs. That order makes a run of the search lower and print
/// the same variants in the same order. A shape whose name names one setting of the two knobs enumerates
/// that setting alone. The machine at hand then times the setting a dispatch row runs over every
/// scheduling model of the architecture.
///
/// The variants of the table of every shape are followed by those of the coefficient-bit family of the
/// architecture. The family contributes one kernel per scheduling model and per count of data vectors
/// the target allows. The beta of those kernels is the one the greedy builder of the network charges
/// the fewest operations for. The kernel of such a variant reads no matrix argument. The search times
/// such a kernel beside the table of the same shape. That comparison tells whether baking the
/// coefficients of the default encode matrix into the code beats reading the coefficients.
fn enumerate(
    targets: &[&'static Target],
    shapes: &[SearchShape],
    models: &'static [SearchModel],
) -> Grid {
    let mut variants = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    // The kernels the lower command already writes for the architecture. A variant of one of them is
    // left out. The package that holds the generated file of the search holds that kernel too, so the
    // file would declare the symbols of the kernel a second time. The harness needs no variant of the
    // committed kernel either. A pinned kernel of a shape is the code the dispatch of go/ runs for that
    // shape today. The harness times that pinned kernel as the base of the shape.
    let goarch = targets.first().map_or("", |t| t.goarch);
    let committed = committed_kernel_names(goarch);
    let committed_cbit = committed_cbit_names(goarch);
    for sh in shapes {
        for t in targets {
            for m in models {
                let knobs = ranked_knobs(t, sh.shape.inputs, sh.shape.outputs);
                for kn in knobs
                    .into_iter()
                    .filter(|kn| sh.setting.is_none_or(|want| *kn == want))
                {
                    let mut k = Kernel::new_form(
                        t,
                        sh.shape.inputs,
                        sh.shape.outputs,
                        kn.vectors,
                        kn.hoist,
                        m.short,
                        false,
                    );
                    k.mcpu = Some(m.mcpu);
                    if committed.contains(k.name.as_str()) {
                        continue;
                    }
                    let impl_ = kn.impl_();
                    variants.push(Variant {
                        insns: 0,
                        cycles: 0.0,
                        kept: false,
                        drop: String::new(),
                        s: String::new(),
                        decl: String::new(),
                        name: format!("{}_{}_{}", t.name, impl_, m.short),
                        setting: format!("{}_{}", t.name, impl_),
                        k: Some(k),
                        model: m,
                        shape: sh.shape,
                        cbit: false,
                    });
                }
            }
        }
        cbit_variants(
            targets,
            sh,
            goarch,
            models,
            &committed_cbit,
            &mut variants,
            &mut skipped,
        );
    }
    Grid { variants, skipped }
}

/// The committed coefficient-bit kernels of an architecture, which the generated file of the search must
/// not declare a second time.
fn committed_cbit_names(goarch: &str) -> HashSet<String> {
    cbit_kernel_names(goarch).into_iter().collect()
}

/// Pushes the variants of the coefficient-bit family of one shape of one architecture. Pushes one
/// kernel per target family of the architecture, per scheduling model of the architecture, and per
/// count of data vectors the target's own `vectors` list allows. The beta of every output of the shape
/// is the one the greedy builder of the network charges the fewest operations for. That is the rule the
/// beta of the committed shapes follows. A family whose multiply reads no operand knows no other beta,
/// so the beta of such a family is 2. A family whose network the builder turns down is left out with
/// its reason, and the run goes on with the other shapes and the table.
fn cbit_variants(
    targets: &[&'static Target],
    sh: &SearchShape,
    goarch: &str,
    models: &'static [SearchModel],
    committed: &HashSet<String>,
    out: &mut Vec<Variant>,
    skipped: &mut Vec<String>,
) {
    let shape = shape_text(sh.shape);
    // The network of a beta of the shape is built once. Two families of one architecture that fold
    // with the same beta share that network. A binary target takes the ternary gates of the same
    // network as two lines of the body each, the way the committed kernel of such a target does.
    let mut nets: Vec<(u8, CbitNet)> = Vec::new();
    for family in CBIT_FAMILIES {
        if family.t.goarch != goarch || !targets.iter().any(|t| t.name == family.t.name) {
            continue;
        }
        let (spec, net) = match cbit_search_net(sh.shape.inputs, sh.shape.outputs, family) {
            Ok(made) => made,
            Err(e) => {
                skipped.push(format!("{shape} of {}: {e}", family.t.name));
                continue;
            }
        };
        let beta = net.beta[0];
        if !nets.iter().any(|(b, _)| *b == beta) {
            nets.push((beta, net));
        }
        let net = nets
            .iter()
            .find(|(b, _)| *b == beta)
            .map(|(_, n)| n)
            .expect("the network of the beta was built above");
        for m in models {
            for u in family
                .t
                .vectors
                .iter()
                .copied()
                .filter(|&u| sh.setting.is_none_or(|kn| kn.vectors == u))
            {
                let k = cbit_kernel(family, &spec, u, false, net, Some(m));
                if committed.contains(k.name.as_str()) {
                    continue;
                }
                out.push(Variant {
                    insns: 0,
                    cycles: 0.0,
                    kept: false,
                    drop: String::new(),
                    s: String::new(),
                    decl: String::new(),
                    name: format!("{}_cbit{beta}_u{}_{}", family.t.name, u, m.short),
                    setting: format!("{}_cbit{beta}_u{}", family.t.name, u),
                    k: Some(k),
                    model: m,
                    shape: sh.shape,
                    cbit: true,
                });
            }
        }
    }
}

/// The names of the kernels that the lower command writes for an architecture: the kernels of the
/// committed files of the package. The generated file of the search sits in that same package, so the
/// generated file must not declare those kernels a second time.
fn committed_kernel_names(goarch: &str) -> HashSet<String> {
    table_kernels()
        .into_iter()
        .filter(|k| k.target.goarch == goarch)
        .map(|k| k.name)
        .collect()
}

/// The variants of one shape, in the order they were enumerated.
fn shape_variants(variants: &[Variant], sh: ShapeDim) -> Vec<&Variant> {
    variants.iter().filter(|v| v.shape == sh).collect()
}

/// Marks which of the modeled variants of the shape `sh` the search keeps, of both families the shape
/// was enumerated in. The variants of the table and those of the coefficient-bit family are kept apart.
/// The family that the model happens to favor cannot take the whole of the margin and the keep of the
/// shape away from the other family. See [`keep_family`].
fn keep_variants(vs: &mut [Variant], sh: ShapeDim, margin: f64, keep: usize) {
    for cbit in [false, true] {
        keep_family(vs, sh, margin, keep, cbit);
    }
}

/// Marks which of the modeled variants of one family of the shape `sh` the search keeps. The search
/// keeps the leader of every setting of the two knobs of one target: the variant that the model of the
/// shape gives the fewest cycles for. The search keeps, beside those leaders, the best `keep` of the
/// variants that stand within `margin` of the best modeled cycles of the family. The modeled cycles of
/// a variant are counted per 64 bytes of each input. Everything else is marked dropped, with the
/// reason that took it out. The variants of another shape or family are left as they are.
///
/// The search keeps the leader of a setting whatever the modeled cycles of that leader say. A measured
/// setting of a shape can only be timed if the search wrote the setting. The model ranks the settings
/// of a shape on the scheduling model of one CPU, while the machine that times the variants is the
/// machine at hand. The margin and the keep of the command line decide the variants beside the leader
/// of a setting.
fn keep_family(vs: &mut [Variant], sh: ShapeDim, margin: f64, keep: usize, cbit: bool) {
    // A variant of no modeled cycles never reached the model, whatever its reason says.
    let modeled =
        |v: &Variant| v.shape == sh && v.cbit == cbit && v.drop.is_empty() && v.cycles > 0.0;
    let mut best: Option<usize> = None;
    for (i, v) in vs.iter().enumerate() {
        if modeled(v) && (best.is_none() || v.cycles < vs[best.unwrap()].cycles) {
            best = Some(i);
        }
    }
    let Some(at) = best else {
        for v in vs.iter_mut() {
            if v.shape == sh && v.cbit == cbit && v.drop.is_empty() {
                v.drop = format!(
                    "no {}variant of the shape reached the model",
                    if cbit { "coefficient-bit " } else { "" }
                );
            }
        }
        return;
    };
    let best_cycles = vs[at].cycles;
    // The leader of every setting of the shape. The model of the shape gives the leader the fewest
    // cycles for among the variants of one target with one setting of the two knobs. The name breaks a
    // tie, so the same run of gen writes the same variants twice.
    let mut leaders: Vec<usize> = Vec::new();
    for (i, v) in vs.iter().enumerate() {
        if !modeled(v) {
            continue;
        }
        match leaders.iter().position(|&j| vs[j].setting == v.setting) {
            Some(at) => {
                let j = leaders[at];
                if v.cycles < vs[j].cycles || (v.cycles == vs[j].cycles && v.name < vs[j].name) {
                    leaders[at] = i;
                }
            }
            None => leaders.push(i),
        }
    }
    for &i in &leaders {
        vs[i].kept = true;
    }
    // The variants within the margin, the fastest first. The name breaks a tie, so the choice of which
    // keep of them to write does not depend on the order the variants were enumerated in.
    let limit = best_cycles * (1.0 + margin);
    let mut within: Vec<usize> = (0..vs.len())
        .filter(|&i| modeled(&vs[i]) && vs[i].cycles <= limit)
        .collect();
    within.sort_by(|&i, &j| {
        if vs[i].cycles != vs[j].cycles {
            vs[i]
                .cycles
                .partial_cmp(&vs[j].cycles)
                .unwrap_or(std::cmp::Ordering::Equal)
        } else {
            vs[i].name.cmp(&vs[j].name)
        }
    });
    for (rank, &i) in within.iter().enumerate() {
        if rank < keep {
            vs[i].kept = true;
            continue;
        }
        if vs[i].kept {
            continue; // the leader of its setting, which the keep of the shape does not take away
        }
        vs[i].drop = format!("within the margin, {rank} variants of the family are modeled faster");
    }
    for v in vs.iter_mut() {
        if v.shape != sh || v.cbit != cbit || v.kept || !v.drop.is_empty() {
            continue;
        }
        if !modeled(v) {
            v.drop = "no cycles of its own reached the model".to_string();
        } else if v.cycles / best_cycles - 1.0 > margin {
            v.drop = format!(
                "{:.0} percent over the best modeled cycles of the shape",
                100.0 * (v.cycles / best_cycles - 1.0)
            );
        }
    }
}

/// Marks every variant of the shape `sh` that reached the model as kept. A shape whose name names one
/// setting of the two knobs needs that. The model of a shape ranks the scheduling models of one setting
/// against each other on the pipeline of one CPU. That ranking is not what the machine at hand is timed
/// on. Every model of the setting has to stand in the binary that `BenchmarkGF256Search` runs, because
/// the run of that benchmark is what decides between the models.
fn keep_setting_variants(vs: &mut [Variant], sh: ShapeDim) {
    for v in vs.iter_mut().filter(|v| v.shape == sh && v.cycles > 0.0) {
        v.kept = true;
        v.drop.clear();
    }
}

/// The columns of the table of the gen part. The modeled cycles are those of one pass through the
/// block loop per 64 bytes of each input, which is what the variants of one shape are compared on.
const VARIANT_HEAD: &[&str] = &["shape", "variant", "model", "insns", "cycles", "verdict"];

/// Writes one line per variant of every shape, in the order they were enumerated, and colors the kept
/// ones.
fn print_variants(x: &Out, shapes: &[SearchShape], variants: &[Variant]) {
    let head: Vec<String> = VARIANT_HEAD.iter().map(|h| h.to_string()).collect();
    let mut rows: Vec<Vec<String>> = Vec::new();
    for sh in shapes {
        for v in shape_variants(variants, sh.shape) {
            let verdict = if v.kept {
                x.green("kept")
            } else if !v.drop.is_empty() {
                x.yellow(&v.drop)
            } else {
                x.yellow("dropped")
            };
            rows.push(vec![
                shape_text(sh.shape),
                v.name.clone(),
                v.model.mcpu.to_string(),
                v.insns.to_string(),
                cycles_text(v.cycles),
                verdict,
            ]);
        }
    }
    print_rows(x, &head, &rows);
}

/// Renders the modeled cycles of a variant, or a dash for one that never reached the model.
pub(crate) fn cycles_text(v: f64) -> String {
    if v == 0.0 {
        return "-".to_string();
    }
    format!("{v:.2}")
}

/// The block loop of the function `name` of an llc listing, with the count of the instructions in that
/// loop. The block loop holds the lines between the label a backward branch returns to and that branch.
/// Of the loops of the function, the search returns the widest. A kernel runs the block loop once per
/// block of a shard. The prologue that reads the slice headers and the coefficients runs once for the
/// whole call. The search therefore compares the throughput of the block loop alone.
/// [`listing_function`] of the body extraction reads the listing.
fn block_loop(listing: &str, name: &str) -> Result<(String, usize), String> {
    let f = listing_function(listing, name)?;
    let mut range: Option<(usize, usize)> = None;
    for &(i, target) in &f.branches {
        // A label a listing writes twice belongs to its last line, as the table of the Go tool holds
        // the line the label was last seen on.
        let Some(&(_, at_line)) = f.labels.iter().rev().find(|(l, _)| *l == target) else {
            continue;
        };
        if !is_backward(at_line, i) {
            continue;
        }
        if range.is_none_or(|(from, to)| i - at_line > to - from) {
            range = Some((at_line, i));
        }
    }
    let Some((from, to)) = range else {
        return Err(format!(
            "{name}: the listing holds no loop that returns to a label of the function"
        ));
    };
    let mut b = String::new();
    let mut insns = 0;
    for line in &f.lines[from..=to] {
        let l = trim_right(line);
        let plain = trim_left(line);
        if plain.is_empty()
            || label_definition(plain).is_some()
            || plain.starts_with(".p2align")
            || plain.starts_with('#')
        {
            continue;
        }
        if !b.is_empty() {
            b.push('\n');
        }
        b.push_str(l);
        insns += 1;
    }
    Ok((b, insns))
}

/// Runs llvm-mca over the block loop of a variant and returns the cycles it models for one pass
/// through the loop. The scheduling model is that of the CPU the machine at hand is to be timed as,
/// whatever model llc wrote the loop for. The same loop run through the model of another CPU shows
/// how much of the cost of the loop that CPU would see.
fn mca_cycles(
    llvm: &Llvm,
    t: &Target,
    loop_text: &str,
    mca_cpu: &str,
    iterations: usize,
) -> Result<f64, String> {
    let text = if t.intel {
        // The listings hold Intel syntax without the directive that asks for it.
        format!(".intel_syntax noprefix\n{loop_text}")
    } else {
        loop_text.to_string()
    };
    let mattr = format!("-mattr={}", t.mc.join(","));
    let iter = format!("-iterations={iterations}");
    let triple = format!("-mtriple={}", t.triple);
    let cpu = format!("-mcpu={mca_cpu}");
    let args = [&triple[..], &cpu[..], &mattr[..], &iter[..], "-"];
    let out = llvm
        .tool("llvm-mca", &args, text.as_bytes())
        .map_err(|e| format!("-mcpu={mca_cpu}: {e}"))?;
    mca_summary(&String::from_utf8_lossy(&out), iterations)
}

/// The cycles of one iteration out of the summary llvm-mca wrote: the total number of cycles of the
/// run over the number of iterations it modeled them for.
pub(crate) fn mca_summary(out: &str, iterations: usize) -> Result<f64, String> {
    let mut total = 0.0;
    let mut runs = 0usize;
    for line in split_lines(out) {
        let trimmed = line.trim();
        let Some((name, value)) = trimmed.split_once(':') else {
            continue;
        };
        let Ok(v) = value.trim().parse::<f64>() else {
            continue;
        };
        match name.trim() {
            "Total Cycles" => total = v,
            "Iterations" => runs = v as usize,
            _ => {}
        }
    }
    if total <= 0.0 {
        return Err(format!(
            "the output of llvm-mca holds no total cycles:\n{out}"
        ));
    }
    if runs == 0 {
        runs = iterations;
    }
    Ok(total / runs as f64)
}

/// The generated files of an architecture: the assembly of the kept variants, the Go declarations of
/// their glue, and the table of them that the harness of the search reads.
pub(crate) fn search_file_names(goarch: &str) -> [String; 3] {
    let stem = format!("{SEARCH_STEM}{goarch}");
    [
        format!("{stem}.s"),
        format!("{stem}.go"),
        format!("{stem}_test.go"),
    ]
}

/// The build constraint of the generated files: the tag of the search beside the line of
/// galois_gen_amd64.go, so that a normal build of the package sees none of them.
fn search_build_line() -> String {
    format!("{SEARCH_TAG} && {BUILD_LINE}")
}

/// The front of every generated file of the search: the line that says what wrote it, the header of
/// the package, and its build constraint.
fn search_file_head() -> String {
    file_head(SEARCH_GENERATOR, &search_build_line())
}

/// Writes the generated files of an architecture into `dir` and returns their names.
fn write_search_files(goarch: &str, dir: &Path, kept: &[&Variant]) -> Result<[String; 3], String> {
    let names = search_file_names(goarch);
    let mut s = search_file_head();
    s.push_str(ASM_HEAD);
    let mut decl = search_file_head();
    decl.push_str(GO_HEAD);
    for v in kept {
        s.push_str(&v.s);
        decl.push_str(&v.decl);
    }
    for (i, text) in [s.as_bytes(), decl.as_bytes()].into_iter().enumerate() {
        let path = dir.join(&names[i]);
        fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let test = search_test_file(goarch, kept)?;
    let path = dir.join(&names[2]);
    fs::write(&path, test).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(names)
}

/// The comment and the head of the table of variants that the generated test file writes. The test and
/// the benchmark that read the table are the harness of the search, which is the committed
/// galois_gf256_search_test.go of the package.
const SEARCH_TABLE_HEAD: &str = "
// searchShapes are the shapes the search kept variants for, each of them with the variants of that
// shape in the order gen lowered them. The base of a shape is none of them: the harness of the search
// takes it from the dispatch table the machine running the benchmark chooses, and times the variants
// beside it under the name base.
var searchShapes = []gf256SearchShape{
";

/// The benchmark that the generated test file writes beside the table. The sizes of the harness of the
/// search are those of the two layouts the search itself is written for. A dispatch row of a target is
/// decided at the shard that the block of the shape's own layout gives every shard. The harness names
/// those shard sizes as constants of the two layouts, and no benchmark of the harness times a variant
/// at them. This benchmark times the base of a shape and every variant kept for it at that shard size
/// and at the short call. The two families of a shape are compared on those two sizes.
const SEARCH_BLOCK_BENCH: &str = "
// BenchmarkGF256SearchBlock times the base of every searched shape and every variant kept for it at the
// two sizes of gf256SearchBlockSizes: the short call of 4096 bytes, and the shard that a block of 1 MiB
// of the shape gives every shard of the block, which is 131072 bytes for a shape of 8 inputs and 87382
// for one of 12. That shard is the size a storage server of the layout codes at a time and the size a
// row of a dispatch table is pinned for, which neither of the sizes of gf256SearchSizes is. The run of a
// variant of the coefficient-bit family stands beside those of the table variants of its shape, which is
// what tells whether the coefficients baked into the code of a kernel pay at the size a server codes at.
// BenchmarkGF256Search times the same codes at the sizes of the search itself, and the code that a
// dispatch table runs for a shape at the sizes of the two layouts is BenchmarkGF256SearchTableBase of the
// harness. A run is named BenchmarkGF256SearchBlock/<shape>/<variant>/<size>, where the code the dispatch
// of this machine chose runs under the variant name base.
func BenchmarkGF256SearchBlock(b *testing.B) {
	for _, sh := range searchShapes {
		b.Run(sh.name, func(b *testing.B) {
			base := gf256SearchBaseOf(b, sh)
			block := gf256SearchBlock(b, sh, base)
			sizes := gf256SearchBlockSizes(sh)
			b.Run(\"base\", func(b *testing.B) {
				gf256SearchBenchBase(b, sh, block, sizes, base)
			})
			for i := range sh.variants {
				v := sh.variants[i]
				b.Run(v.name, func(b *testing.B) {
					if v.ready != nil && !v.ready() {
						b.Skipf(\"%s is built with a CPU feature this machine does not report\", v.name)
					}
					call := gf256SearchCallOf(sh, &v, base.rows)
					gf256SearchBenchCall(b, sh, block, sizes, call)
				})
			}
		})
	}
}
";

/// The generated test file of an architecture: the table of the kept variants of every shape, formatted
/// the way gofmt writes Go.
fn search_test_file(goarch: &str, kept: &[&Variant]) -> Result<Vec<u8>, String> {
    let mut b = String::new();
    b.push_str(&search_file_head());
    b.push_str("package reedsolomon\n\nimport \"testing\"\n");
    b.push_str(SEARCH_TABLE_HEAD);
    // The variants of one shape follow one another, the order enumerate gave them.
    let mut i = 0;
    while i < kept.len() {
        let sh = kept[i].shape;
        let mut j = i;
        while j < kept.len() && kept[j].shape == sh {
            j += 1;
        }
        b.push_str(&format!(
            "\t{{\n\t\tname: {:?},\n\t\tinputs: {},\n\t\toutputs: {},\n\t\tvariants: []gf256SearchVariant{{\n",
            shape_text(sh),
            sh.inputs,
            sh.outputs,
        ));
        for v in &kept[i..j] {
            b.push_str(&format!("\t\t\t{}\n", variant_of(v)));
        }
        b.push_str("\t\t},\n\t},\n");
        i = j;
    }
    b.push_str("}\n");
    b.push_str(SEARCH_BLOCK_BENCH);
    gofmt(&b, goarch)
}

/// One line of the table of the generated test file. The line names the variant and the bytes one
/// iteration of the block loop of the variant covers. The line names the form of the coefficient
/// argument the target of the variant reads and the gate of the CPU features of that target. The line
/// names the kernel of the assembly gen wrote. A variant of the coefficient-bit family names the family
/// in place of the form of a coefficient argument, because no kernel of the family takes one.
fn variant_of(v: &Variant) -> String {
    let k =
        v.k.as_ref()
            .expect("a kept variant names the kernel gen lowered");
    let target = k.target;
    let mut parts: Vec<String> = vec![
        format!("name: {:?}", v.name),
        format!("bytes: {}", k.bytes()),
    ];
    if v.cbit {
        parts.push("cbit: true".to_string());
    } else {
        parts.push(format!("nibble: {}", target.nibble));
    }
    if !target.ready.is_empty() {
        parts.push(format!("ready: {}", target.ready));
    }
    parts.push(format!("kernel: {}", k.name));
    format!("{{{}}},", parts.join(", "))
}

/// Asks `gofmt` to format a generated Go file, which writes the bytes that the go/format package of
/// the Go tool writes. A file that is no Go fails the run.
fn gofmt(src: &str, goarch: &str) -> Result<Vec<u8>, String> {
    let mut child = Command::new("gofmt")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("gofmt: {e}"))?;
    let input = src.as_bytes().to_vec();
    let stdin = child.stdin.take();
    let writer = std::thread::spawn(move || {
        if let Some(mut stdin) = stdin {
            let _ = stdin.write_all(&input);
        }
    });
    let out = child
        .wait_with_output()
        .map_err(|e| format!("gofmt: {e}"))?;
    let _ = writer.join();
    if !out.status.success() {
        let text = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "the generated test file of {goarch} is no Go: {}",
            text.trim()
        ));
    }
    Ok(out.stdout)
}

/// The gen part of the search: lower every variant of an architecture, model its block loop, and
/// write the kept ones with the table of them into the package.
pub(crate) struct SearchGenCmd {
    pub paths: Paths,
    pub arch: String,
    pub mca_cpu: String,
    pub shapes: Vec<String>,
    pub keep: i64,
}

impl SearchGenCmd {
    pub(crate) fn summary() -> &'static str {
        "lower every variant of an architecture, model its loop, and write the kept ones"
    }

    pub(crate) fn detail() -> &'static str {
        "Every variant of the architecture is lowered with the steps of the lower command, its\n\
         block loop is modeled with llvm-mca, and those within 10 percent of the best modeled cycles\n\
         per 64 bytes of each input are kept, at most --keep of the variants of each of the two\n\
         families of a shape. The fastest variant of every setting of the two knobs of every target\n\
         of a shape is kept beside them whatever the\n\
         model says, so that the machine that times the variants sees every setting of a shape. The\n\
         kept ones go into galois_gf256search_<arch>.s and .go of the go/ package, and the table of\n\
         them goes into galois_gf256search_<arch>_test.go, which the harness of the search of the\n\
         same package reads.\n\
         A shape of --shapes may name one setting of the two knobs behind a slash, as 12x4/u1l, and then\n\
         only that setting of the shape is enumerated. Every scheduling model of such a setting is kept\n\
         beside them, because the model of the shape ranks the models of a setting on one pipeline and\n\
         the benchmark of the machine at hand is what decides between those models.\n\
         Beside the variants of the table of a shape the command enumerates those of the\n\
         coefficient-bit family of the architecture: one kernel per family of it, per scheduling model,\n\
         and per count of data vectors the target allows, folded with the beta the greedy builder of the\n\
         network charges the fewest operations for, or with 2 for a family whose multiply reads no\n\
         operand and knows no other beta. The kernel of such a variant reads no matrix argument, and its\n\
         name carries cbit and that beta, which is what tells the two families apart in every table of\n\
         the search. A shape whose network the builder turns down is reported with its reason and left\n\
         out, and the run goes on with the other shapes and the table.\n\
         TestGF256Search runs every variant against the portable kernel, and BenchmarkGF256Search\n\
         times every variant of a shape beside the base of that shape, under the name\n\
         BenchmarkGF256Search/<shape>/<variant>/<size>. BenchmarkGF256SearchBlock times the same codes\n\
         at the short call of 4096 bytes and at the shard that a block of 1 MiB of the shape gives every\n\
         shard of the block, which is the size a storage server codes at. The base is the kernel that the\n\
         dispatch of the package chose for the shape on the machine that runs the benchmark, or the\n\
         portable kernel where no dispatch table holds a row of the shape. All three files carry the\n\
         build tag gf256search, which a normal build of the package does not have."
    }

    pub(crate) fn run(&self, x: &Out) -> Result<(), String> {
        let mut paths = self.paths.clone();
        paths.resolve()?;
        let models = search_models(&self.arch);
        let targets = search_targets(&self.arch);
        if targets.is_empty() {
            return Err(format!(
                "no target file of {} lowers to {}",
                paths.mlir, self.arch
            ));
        }
        let shapes = parse_shapes(&self.shapes)?;
        if self.keep < 1 {
            return Err(format!(
                "--keep wants at least 1 variant per shape, not {}",
                self.keep
            ));
        }
        let mca_cpu = if self.mca_cpu.is_empty() {
            targets[0].mcpu.to_string()
        } else {
            self.mca_cpu.clone()
        };
        let Grid {
            mut variants,
            skipped,
        } = enumerate(&targets, &shapes, models);
        x.plain(&format!(
            "{}: {} {} of {} {} over {} {}, {} scheduling {}",
            self.arch,
            variants.len(),
            plural(variants.len() as i64, "variant"),
            targets.len(),
            plural(targets.len() as i64, "target"),
            shapes.len(),
            plural(shapes.len() as i64, "shape"),
            models.len(),
            plural(models.len() as i64, "model"),
        ));
        let cbit = variants.iter().filter(|v| v.cbit).count();
        if cbit > 0 {
            x.plain(&format!(
                "  {} {} of the coefficient-bit family read no matrix and fold the default parity \
                 rows of their shape into their levels",
                cbit,
                plural(cbit as i64, "variant"),
            ));
        }
        for why in &skipped {
            x.plain(&x.yellow(&format!("  skip   {why}")));
        }
        x.plain(&format!(
            "  llvm-mca -mtriple={} -mcpu={mca_cpu} -iterations={SEARCH_ITERATIONS}, keeping the {} \
             best per shape within {:.0} percent and the fastest of every setting of every target",
            targets[0].triple,
            self.keep,
            100.0 * SEARCH_MARGIN,
        ));
        let mut narrowed: Vec<String> = Vec::new();
        for sh in &shapes {
            if let Some(kn) = sh.setting {
                narrowed.push(format!("{} runs {}", shape_text(sh.shape), kn.impl_()));
            }
        }
        if !narrowed.is_empty() {
            x.plain(&format!(
                "  {} name one setting of the two knobs and keep it of every scheduling model, which \
                 is what the run of the benchmark decides between: {}",
                plural(narrowed.len() as i64, "shape"),
                narrowed.join(", ")
            ));
        }

        let llvm = Llvm::new((!paths.llvm.is_empty()).then(|| PathBuf::from(&paths.llvm)));
        let work = WorkDir::of(&paths.work)?;
        let run = work.dir("search");
        let d = Lowering::new(llvm.clone(), PathBuf::from(&paths.mlir), run.to_path_buf());
        let results = par_each(variants.len(), |i| {
            lower_and_model_one(&d, &llvm, &variants[i], &mca_cpu)
        });
        for (i, v) in variants.iter_mut().enumerate() {
            match results[i] {
                Ok(ref made) => {
                    v.s.clone_from(&made.s);
                    v.decl.clone_from(&made.decl);
                    v.insns = made.insns;
                    v.cycles = made.cycles;
                    x.step(&format!(
                        "{}: {} instructions in the block loop, {:.2} cycles per 64 bytes of each \
                         input",
                        v.name, made.insns, made.cycles
                    ));
                }
                Err(ref e) => {
                    let name = v.name.clone();
                    let cbit = v.cbit;
                    v.drop = e.clone();
                    if cbit {
                        // A kernel of the family that lowers no loop the registers hold is a setting
                        // the target does not offer, not a run that went wrong.
                        x.plain(&x.yellow(&format!("  skip   {name}: {e}")));
                    } else {
                        x.fail(&format!("{name}: {e}"));
                    }
                }
            }
        }
        for sh in &shapes {
            keep_variants(&mut variants, sh.shape, SEARCH_MARGIN, self.keep as usize);
            if sh.setting.is_some() {
                keep_setting_variants(&mut variants, sh.shape);
            }
        }
        x.plain("");
        print_variants(x, &shapes, &variants);

        let kept: Vec<&Variant> = variants.iter().filter(|v| v.kept).collect();
        if kept.is_empty() {
            return Err(format!(
                "no variant of {} survived the model of -mcpu={}: {} were lowered",
                self.arch,
                mca_cpu,
                variants.len()
            ));
        }
        let names = write_search_files(&self.arch, Path::new(&paths.out), &kept)?;
        x.step(&format!(
            "wrote {} variants of {}: {}",
            kept.len(),
            self.arch,
            names.join(", ")
        ));
        x.plain(&format!(
            "time them with {}, then record the winner with {}",
            x.cyan("go test -tags gf256search -bench BenchmarkGF256Search ."),
            x.cyan("xtask search pick -cpu <cpu> <output>"),
        ));
        Ok(())
    }
}

/// The generated assembly of a variant, its declaration, and what the model said about its loop.
pub(crate) struct Modeled {
    pub s: String,
    pub decl: String,
    pub insns: usize,
    pub cycles: f64,
}

/// Lowers one variant with the steps of the lower command and models the block loop of the variant.
/// The result holds the generated text beside the instructions of the loop and the cycles of the loop
/// per 64 bytes of each input. A variant of the coefficient-bit family is left out when its loop reaches
/// the stack of the call. The count of data vectors of such a setting does not hold a register apiece.
/// The kernel of the next count down is the one that says what the family reaches on this machine.
fn lower_and_model_one(
    d: &Lowering,
    llvm: &Llvm,
    v: &Variant,
    mca_cpu: &str,
) -> Result<Modeled, String> {
    let k =
        v.k.as_ref()
            .expect("an enumerated variant names its kernel");
    let made = d.generate(k)?;
    let (loop_text, insns) = block_loop(&made.listing, &k.name)?;
    if v.cbit && spills_to_stack(&loop_text, k.target.intel) {
        return Err(format!(
            "the block loop reaches the stack of the call, so the {} data vectors of the setting do \
             not each hold a register",
            k.vectors
        ));
    }
    let cycles = mca_cycles(llvm, k.target, &loop_text, mca_cpu, SEARCH_ITERATIONS)?;
    Ok(Modeled {
        s: made.s,
        decl: made.decl,
        insns,
        cycles: cycles * MEASURE_BYTES / k.bytes() as f64,
    })
}

/// Reports whether the block loop of a listing reads or writes through the stack of the call of the
/// loop. The listings are those of the integrated assembler of the target. That assembler names the
/// stack pointer of an Arm function `sp`, and that of an x86 function of the 64-bit ABI `rsp`. An x86
/// frame that keeps a frame pointer names the stack pointer `rbp`. The test matches whole words only.
/// A label or a symbol that merely holds one of those letters in the name names no register.
fn spills_to_stack(loop_text: &str, intel: bool) -> bool {
    let stack: &[&str] = if intel { &["rsp", "rbp"] } else { &["sp"] };
    loop_text
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|word| stack.contains(&word))
}

/// The line the run script of a machine writes in front of the benchmarks of one of its cores.
fn re_core() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"^== core ([0-9]+)$").expect("core line"))
}

/// The benchmark output of one core of a machine. The struct holds the core of the line of the file
/// that named the section, empty for a file that holds no such line. The struct holds the MB/s that
/// every search benchmark line of the section reported.
pub(crate) struct PickSection {
    pub core: String,
    pub runs: Vec<BenchRun>,
}

/// The sections of a benchmark output, in the order of the file. A run on a machine with two kinds of
/// cores times the benchmarks on both kinds of core. The run writes a line of "== core <n>" in front of
/// the benchmarks of each core. A file with no such line is one section of its own.
pub(crate) fn parse_bench_sections(text: &str) -> Vec<PickSection> {
    let mut out: Vec<PickSection> = Vec::new();
    let mut core = String::new();
    let mut lines: Vec<&str> = Vec::new();
    for line in split_lines(text) {
        if let Some(caps) = re_core().captures(line.trim()) {
            flush_section(&mut out, &core, &lines);
            core = caps[1].to_string();
            lines = Vec::new();
            continue;
        }
        lines.push(line);
    }
    flush_section(&mut out, &core, &lines);
    // The lines the script writes in front of the first core name the machine, not a core of it.
    let cored = has_core(&out);
    out.retain(|s| !s.core.is_empty() || !cored);
    out
}

/// Adds the runs of `lines` to `out` as the section of the core `core`, when they hold a benchmark of
/// the search.
fn flush_section(out: &mut Vec<PickSection>, core: &str, lines: &[&str]) {
    let kept: Vec<BenchRun> = parse_bench_output(&lines.join("\n"))
        .into_iter()
        .filter(|r| is_search_bench(&r.name))
        .collect();
    if !kept.is_empty() {
        out.push(PickSection {
            core: core.to_string(),
            runs: kept,
        });
    }
}

/// Reports whether the name of a benchmark line of a file names one of the two benchmarks that time
/// the variants of a shape beside the base of the shape.
fn is_search_bench(name: &str) -> bool {
    [SEARCH_BENCHMARK, SEARCH_BLOCK_BENCHMARK]
        .iter()
        .any(|b| name.starts_with(&format!("{b}/")))
}

/// Reports whether any section of the file came from a line naming a core.
fn has_core(sections: &[PickSection]) -> bool {
    sections.iter().any(|s| !s.core.is_empty())
}

/// The name of one benchmark line of the search: the shape, the variant and the shard size it ran at.
pub(crate) struct SearchBench {
    pub shape: ShapeDim,
    pub variant: String,
    pub size: i32,
}

impl SearchBench {
    /// The name the benchmark ran under, rebuilt from the shape, the variant and the shard size. The
    /// round trip between it and `parse_search_bench` is what shows that the reader reads all of a
    /// name and the writer of a table names the same benchmark.
    #[cfg(test)]
    pub fn string(&self) -> String {
        format!(
            "{SEARCH_BENCHMARK}/{}/{}/{}",
            shape_text(self.shape),
            self.variant,
            self.size
        )
    }
}

/// The name a benchmark of the search printed: BenchmarkGF256Search/12x4/neon_u2l_x925/87360, or the
/// same run of the benchmark that times the variants at the sizes of the block of the shape.
fn parse_search_bench(name: &str) -> Option<SearchBench> {
    let rest = [SEARCH_BENCHMARK, SEARCH_BLOCK_BENCHMARK]
        .iter()
        .find_map(|b| name.strip_prefix(&format!("{b}/")))?;
    let parts: Vec<&str> = rest.split('/').collect();
    if parts.len() != 3 || parts[1].is_empty() {
        return None;
    }
    let dims = parse_shape_name(parts[0])?;
    if dims.0 < 1 || dims.1 < 1 {
        return None;
    }
    let size = parts[2].parse::<i32>().ok()?;
    if size <= 0 {
        return None;
    }
    Some(SearchBench {
        shape: ShapeDim {
            inputs: dims.0,
            outputs: dims.1,
        },
        variant: parts[1].to_string(),
        size,
    })
}

/// The runs of one variant of one shape of one section, the MB/s of each shard size it was timed at.
#[derive(Clone)]
pub(crate) struct VariantRuns {
    pub variant: String,
    pub runs: BTreeMap<i32, Vec<f64>>,
}

impl VariantRuns {
    /// The runs of the variant at `size`, and none for a size the file never timed it at.
    fn at(&self, size: i32) -> &[f64] {
        match self.runs.get(&size) {
            Some(v) => v.as_slice(),
            None => &[],
        }
    }
}

/// The runs of every variant of one shape of one section.
#[derive(Clone)]
pub(crate) struct ShapeRuns {
    pub shape: ShapeDim,
    pub variants: Vec<VariantRuns>,
    pub sizes: Vec<i32>,
}

impl ShapeRuns {
    /// The runs of a variant of the shape, and nothing for one the file never named.
    pub fn find(&self, variant: &str) -> Option<&VariantRuns> {
        self.variants.iter().find(|v| v.variant == variant)
    }
}

/// Gathers the benchmark lines of one section into its shapes, its variants and the shard sizes it
/// timed, the shapes in the order the file named them first.
pub(crate) fn shape_runs_of(runs: &[BenchRun]) -> Result<Vec<ShapeRuns>, String> {
    let mut order: Vec<ShapeRuns> = Vec::new();
    for r in runs {
        let Some(name) = parse_search_bench(&r.name) else {
            continue;
        };
        let at = match order.iter().position(|sh| sh.shape == name.shape) {
            Some(at) => at,
            None => {
                order.push(ShapeRuns {
                    shape: name.shape,
                    variants: Vec::new(),
                    sizes: Vec::new(),
                });
                order.len() - 1
            }
        };
        let sh = &mut order[at];
        let vat = match sh.variants.iter().position(|v| v.variant == name.variant) {
            Some(vat) => vat,
            None => {
                sh.variants.push(VariantRuns {
                    variant: name.variant.clone(),
                    runs: BTreeMap::new(),
                });
                sh.variants.len() - 1
            }
        };
        sh.variants[vat]
            .runs
            .entry(name.size)
            .or_default()
            .push(r.mbps);
    }
    if order.is_empty() {
        return Err(format!(
            "the file holds no benchmark line of {SEARCH_BENCHMARK}"
        ));
    }
    for sh in order.iter_mut() {
        // The sizes are those any variant of the shape was timed at. A file that timed one variant at
        // a size the others were not still has that size in the table of the file.
        let mut sizes: Vec<i32> = Vec::new();
        for v in &sh.variants {
            for &size in v.runs.keys() {
                if !sizes.contains(&size) {
                    sizes.push(size);
                }
            }
        }
        sizes.sort_unstable();
        sh.sizes = sizes;
    }
    Ok(order)
}

/// The columns of the table of the pick part: the MB/s of every variant beside those of the base, the
/// smallest and the largest run of each of them. No ratio column: the medians are what to read.
const PICK_HEAD: &[&str] = &[
    "shape/size",
    "variant",
    "base MB/s",
    "base min",
    "base max",
    "MB/s",
    "min",
    "max",
];

/// Writes the runs of one shape: every variant of it at every shard size the file timed, the median of
/// the base beside each line.
fn print_shape(x: &Out, sh: &ShapeRuns) {
    let base = sh.find(SEARCH_BASE);
    let mut rows: Vec<Vec<String>> = Vec::new();
    for &size in &sh.sizes {
        let b = match base {
            Some(v) => bench_stats(v.at(size)),
            None => bench_stats(&[]),
        };
        for v in &sh.variants {
            let s = bench_stats(v.at(size));
            let mut row = vec![
                format!("{}/{}", shape_text(sh.shape), size),
                v.variant.clone(),
            ];
            row.extend(stat_cells(b));
            row.extend(stat_cells(s));
            rows.push(row);
        }
    }
    x.plain("");
    let head: Vec<String> = PICK_HEAD.iter().map(|h| h.to_string()).collect();
    print_rows(x, &head, &rows);
}

/// The columns that set the fastest variant of the table of a shape beside the fastest variant of the
/// coefficient-bit family of the shape, at one shard size. The last column holds the MB/s of the
/// coefficient-bit variant over those of the table variant.
const FAMILY_HEAD: &[&str] = &[
    "shape/size",
    "table variant",
    "table MB/s",
    "cbit variant",
    "cbit MB/s",
    "cbit/table",
];

/// Writes the fastest variant of the table of one shape beside the fastest variant of the
/// coefficient-bit family of the shape. The table holds a row for every shard size the file timed. Each
/// row holds the median MB/s of the two variants and the median of the coefficient-bit variant over that
/// of the table variant. The base of the shape stands in the table family, because the base is the code
/// this package runs for the shape today. A variant of the coefficient-bit family is only one of the
/// codes that have to beat the base. A family the file timed no variant of at that size is written as a
/// dash.
fn print_families(x: &Out, sh: &ShapeRuns) {
    let cell = |best: &Option<(String, BenchStat)>, names_kernel: bool| match best {
        Some((name, _)) if names_kernel => name.clone(),
        Some((_, s)) => stat_cells(*s)[0].clone(),
        None => "-".to_string(),
    };
    let mut rows: Vec<Vec<String>> = Vec::new();
    for &size in &sh.sizes {
        let table = best_of_family(sh, size, false);
        let cbit = best_of_family(sh, size, true);
        let ratio = match (&table, &cbit) {
            (Some((_, t)), Some((_, c))) if t.median > 0.0 => {
                format!("{:.2}", c.median / t.median)
            }
            _ => "-".to_string(),
        };
        rows.push(vec![
            format!("{}/{}", shape_text(sh.shape), size),
            cell(&table, true),
            cell(&table, false),
            cell(&cbit, true),
            cell(&cbit, false),
            ratio,
        ]);
    }
    x.plain("");
    let head: Vec<String> = FAMILY_HEAD.iter().map(|h| h.to_string()).collect();
    print_rows(x, &head, &rows);
}

/// The variant of one family of the shape with the highest median at `size`, beside the statistics of
/// that variant. The result is nothing for a family the file timed no variant of at that size. The name
/// breaks a tie between two variants, so the same file always names the same pair of variants.
fn best_of_family(sh: &ShapeRuns, size: i32, cbit: bool) -> Option<(String, BenchStat)> {
    let mut best: Option<(String, BenchStat)> = None;
    for v in &sh.variants {
        // The base of the shape is the code this package runs for the shape today, of whatever family
        // that code is. For the comparison, the base stands in the table family. The row of a
        // coefficient-bit family stands in the table of the lower command no differently from the row
        // of the table.
        if v.variant == SEARCH_BASE && cbit {
            continue;
        }
        if is_cbit_name(&v.variant) != cbit {
            continue;
        }
        let s = bench_stats(v.at(size));
        if s.runs == 0 {
            continue;
        }
        let better = match &best {
            None => true,
            Some((bn, bstat)) => {
                s.median > bstat.median || (s.median == bstat.median && v.variant < *bn)
            }
        };
        if better {
            best = Some((v.variant.clone(), s));
        }
    }
    best
}

/// The winner of a shape from the runs of one section, with the line that says what was decided. The
/// winner is the variant with the highest median at the largest shard size of the file. The base wins
/// where that variant has not proven itself. That is so where another variant ties with it, and where
/// one of its runs is no faster than the median of the base. A coefficient-bit variant takes no part,
/// because it codes one matrix and the row of a shape codes any.
fn pick_shape(sh: &ShapeRuns) -> Result<(String, String), String> {
    let shape = shape_text(sh.shape);
    let top = *sh
        .sizes
        .last()
        .ok_or_else(|| format!("shape {shape}: no run of it was timed"))?;
    let mut ranked: Vec<(&str, BenchStat)> = sh
        .variants
        .iter()
        .filter(|v| !is_cbit_name(&v.variant))
        .map(|v| (v.variant.as_str(), bench_stats(v.at(top))))
        .filter(|(_, s)| s.runs > 0)
        .collect();
    ranked.sort_by(|a, b| b.1.median.total_cmp(&a.1.median));
    let base = ranked
        .iter()
        .find(|(name, _)| *name == SEARCH_BASE)
        .map(|(_, s)| s.median)
        .ok_or_else(|| {
            format!("shape {shape}: the file holds no run of {SEARCH_BASE} at {top} bytes")
        })?;
    let (name, best) = ranked[0];
    let tied = ranked.get(1).is_some_and(|(_, s)| s.median == best.median);
    if tied || best.min <= base {
        let why = format!("{SEARCH_BASE} stays: no variant beat {base:.2} MB/s at {top} bytes");
        return Ok((SEARCH_BASE.to_string(), why));
    }
    let why = format!(
        "{name} wins with {:.2} MB/s at {top} bytes, {SEARCH_BASE} {base:.2}",
        best.median
    );
    Ok((name.to_string(), why))
}

/// The summary of the pick part of the search, for the help of the command line.
pub(crate) const PICK_SUMMARY: &str = "read a benchmark output and print the winner per shape";

/// The detail of that help.
pub(crate) const PICK_DETAIL: &str = "\
The file is the output of a run of BenchmarkGF256Search or of BenchmarkGF256SearchBlock. pick
prints every variant of a shape beside the base of the shape, with the median, the smallest and
the largest of its runs at each shard size. It prints the fastest table variant beside the
fastest coefficient-bit variant too. A table variant wins a shape when its median at the largest
size beats that of every other table variant and the smallest of its runs beats the median of
the base. A line \"== core <n>\" of the file opens the runs of that core.";

/// Reads the benchmark output `file` and prints the winner of every shape in it.
pub(crate) fn pick(x: &Out, file: &str) -> Result<(), String> {
    let text = fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let sections = parse_bench_sections(&text);
    if sections.is_empty() {
        return Err(format!(
            "{file} holds no benchmark line of {SEARCH_BENCHMARK}"
        ));
    }
    for s in &sections {
        if !s.core.is_empty() {
            x.plain("");
            x.plain(&x.green(&format!("core {}", s.core)));
        }
        for sh in &shape_runs_of(&s.runs).map_err(|e| format!("{file}: {e}"))? {
            print_shape(x, sh);
            print_families(x, sh);
            let (_, why) = pick_shape(sh).map_err(|e| format!("{file}: {e}"))?;
            x.step(&format!("{}: {why}", shape_text(sh.shape)));
        }
    }
    Ok(())
}

/// The clean part of the search: take the generated files of the package away again.
pub(crate) struct SearchCleanCmd {
    pub out: String,
}

impl SearchCleanCmd {
    pub(crate) fn summary() -> &'static str {
        "remove the generated search files of the package"
    }

    pub(crate) fn detail() -> &'static str {
        "gen writes the variants it kept, their declarations and their table into the files named\n\
         galois_gf256search_* of the package, a prefix that the .gitignore of the package keeps out\n\
         of it. clean removes them, of both architectures. The harness that reads the table is a\n\
         committed file of the package, and the table of the winners the pick part wrote is a\n\
         committed file of this repository: clean touches neither of them."
    }

    pub(crate) fn run(&self, x: &Out) -> Result<(), String> {
        let mut out = self.out.clone();
        default_root(&mut out)?;
        let mut removed: Vec<String> = Vec::new();
        for goarch in SEARCH_ARCHS {
            for name in search_file_names(goarch) {
                let path = Path::new(&out).join(&name);
                match fs::remove_file(&path) {
                    Ok(()) => removed.push(name),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(format!("{}: {e}", path.display())),
                }
            }
        }
        if removed.is_empty() {
            x.step(&format!("no generated search file of {out} to remove"));
            return Ok(());
        }
        x.step(&format!("removed {}", removed.join(", ")));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cbit::cheapest_beta;
    use crate::kernels::{GFNI512, Knob, NEON, NEON_NOSHA3, knob, search_knobs};

    /// The two shapes gen searches when `--shapes` names none: the 8 drive layout and the 16 drive
    /// layout of a store.
    const SHAPE_4X4: ShapeDim = ShapeDim {
        inputs: 4,
        outputs: 4,
    };
    const SHAPE_12X4: ShapeDim = ShapeDim {
        inputs: 12,
        outputs: 4,
    };
    /// The 8 drive layout of a store, whose block gives every shard of a 1 MiB block 131072 bytes.
    const SHAPE_8X4: ShapeDim = ShapeDim {
        inputs: 8,
        outputs: 4,
    };
    /// The same two shapes as the names of a `--shapes` list that names no setting of the two knobs.
    const NAME_4X4: SearchShape = SearchShape {
        shape: SHAPE_4X4,
        setting: None,
    };
    const NAME_12X4: SearchShape = SearchShape {
        shape: SHAPE_12X4,
        setting: None,
    };

    /// The names of the settings of the two knobs a target allows.
    fn knob_names(knobs: &[Knob]) -> Vec<String> {
        knobs.iter().map(|k| k.impl_()).collect()
    }

    /// A variant of a shape that reached the model at `cycles` passes per 64 bytes of each input.
    fn modeled(name: &str, cycles: f64, sh: ShapeDim) -> Variant {
        Variant {
            k: None,
            model: &ARM64_MODELS[0],
            shape: sh,
            name: name.to_string(),
            setting: String::new(),
            insns: 0,
            cycles,
            kept: false,
            drop: String::new(),
            s: String::new(),
            decl: String::new(),
            cbit: false,
        }
    }

    /// A variant of a shape that reached the model at `cycles` passes per 64 bytes of each input, of
    /// one target and one setting of the two knobs.
    fn modeled_of(name: &str, setting: &str, cycles: f64, sh: ShapeDim) -> Variant {
        let mut v = modeled(name, cycles, sh);
        v.setting = setting.to_string();
        v
    }

    /// A variant of the coefficient-bit family of a shape, of one target and one setting of the U knob.
    fn modeled_cbit_of(name: &str, setting: &str, cycles: f64, sh: ShapeDim) -> Variant {
        let mut v = modeled_of(name, setting, cycles, sh);
        v.cbit = true;
        v
    }

    /// The variants v0, v1, ... of one shape, each with the modeled cycles of a run of the model.
    fn variants_of(sh: ShapeDim, cycles: &[f64]) -> Vec<Variant> {
        cycles
            .iter()
            .enumerate()
            .map(|(i, c)| modeled(&format!("v{i}"), *c, sh))
            .collect()
    }

    /// The names of the kept variants, in the order they were given.
    fn kept_names(vs: &[Variant]) -> Vec<String> {
        vs.iter()
            .filter(|v| v.kept)
            .map(|v| v.name.clone())
            .collect()
    }

    /// The runs of a variant at each shard size the file timed it at.
    fn runs_at(sizes: &[(i32, &[f64])]) -> BTreeMap<i32, Vec<f64>> {
        sizes.iter().map(|(s, v)| (*s, v.to_vec())).collect()
    }

    /// The cores of the sections, for the message that names them.
    fn cores_of(sections: &[PickSection]) -> Vec<String> {
        sections.iter().map(|s| s.core.clone()).collect()
    }

    /// The variants of a shape, for the message that names them.
    fn variant_names(sh: &ShapeRuns) -> Vec<String> {
        sh.variants.iter().map(|v| v.variant.clone()).collect()
    }

    /// What a Sprintf of the generator left over: the mark fmt writes when the arguments of it do not
    /// answer the verbs of its line.
    fn extra_args(text: &str) -> String {
        for line in text.split('\n') {
            if line.contains("%!") {
                return line.trim().to_string();
            }
        }
        String::new()
    }

    /// The settings of the two knobs a target allows for a shape are those of the kernel table of the
    /// lower command. A NEON target of a shape whose coefficients cannot be held before the block loop
    /// has the settings with the reads inside the block loop alone.
    #[test]
    fn the_knobs_of_a_target_are_those_of_the_kernel_table() {
        assert_eq!(
            knob_names(&search_knobs(&NEON, 4, 4)),
            ["u1h", "u1l", "u2h", "u2l", "u4h", "u4l"],
        );
        assert_eq!(
            knob_names(&search_knobs(&NEON, 12, 4)),
            ["u1l", "u2l", "u4l"]
        );
        assert_eq!(
            knob_names(&search_knobs(&GFNI512, 12, 4)),
            ["u1h", "u1l", "u2h", "u2l"],
        );
    }

    /// One grid of the search: how many variants it holds, in what order, and what they are named,
    /// both in the table and in the assembly.
    #[test]
    fn the_grid_holds_every_variant_of_the_architecture_in_its_order() {
        let models = search_models("arm64");
        let grid = enumerate(&search_targets("arm64"), &[NAME_4X4], &models[..1]);
        let variants = &grid.variants;
        assert!(
            grid.skipped.is_empty(),
            "both families build a kernel of 4x4"
        );
        // Both NEON targets of the architecture and the 256-bit SVE target. The second NEON target has no
        // SHA3, and its kernels carry their own prefix. Between the two settings of the H knob of a setting stands the partial hold. The
        // registers of the target reach the coefficients of the partial hold at one and two data
        // vectors of 4x4 and not at four, where every register is gone. The variants of the
        // coefficient-bit family of the two NEON targets follow those of the table, named with the beta 2
        // their arithmetic multiply knows. The SVE target has no kernel of that family.
        let want: [(&str, &str); 28] = [
            ("neon_u1h_x925", "mulNeon_4x4_mlir_u1h_x925"),
            ("neon_u1p_x925", "mulNeon_4x4_mlir_u1p_x925"),
            ("neon_u1l_x925", "mulNeon_4x4_mlir_u1l_x925"),
            ("neon_u2h_x925", "mulNeon_4x4_mlir_u2h_x925"),
            ("neon_u2p_x925", "mulNeon_4x4_mlir_u2p_x925"),
            ("neon_u2l_x925", "mulNeon_4x4_mlir_u2l_x925"),
            ("neon_u4h_x925", "mulNeon_4x4_mlir_u4h_x925"),
            ("neon_u4l_x925", "mulNeon_4x4_mlir_u4l_x925"),
            ("neonnosha3_u1h_x925", "mulNeonNoSHA3_4x4_mlir_u1h_x925"),
            ("neonnosha3_u1p_x925", "mulNeonNoSHA3_4x4_mlir_u1p_x925"),
            ("neonnosha3_u1l_x925", "mulNeonNoSHA3_4x4_mlir_u1l_x925"),
            ("neonnosha3_u2h_x925", "mulNeonNoSHA3_4x4_mlir_u2h_x925"),
            ("neonnosha3_u2p_x925", "mulNeonNoSHA3_4x4_mlir_u2p_x925"),
            ("neonnosha3_u2l_x925", "mulNeonNoSHA3_4x4_mlir_u2l_x925"),
            ("neonnosha3_u4h_x925", "mulNeonNoSHA3_4x4_mlir_u4h_x925"),
            ("neonnosha3_u4l_x925", "mulNeonNoSHA3_4x4_mlir_u4l_x925"),
            ("sve256_u1h_x925", "mulSve256_4x4_mlir_u1h_x925"),
            ("sve256_u1p_x925", "mulSve256_4x4_mlir_u1p_x925"),
            ("sve256_u1l_x925", "mulSve256_4x4_mlir_u1l_x925"),
            ("sve256_u2h_x925", "mulSve256_4x4_mlir_u2h_x925"),
            ("sve256_u2p_x925", "mulSve256_4x4_mlir_u2p_x925"),
            ("sve256_u2l_x925", "mulSve256_4x4_mlir_u2l_x925"),
            ("neon_cbit2_u1_x925", "mulNeon_4x4_cbit2_u1_x925"),
            ("neon_cbit2_u2_x925", "mulNeon_4x4_cbit2_u2_x925"),
            ("neon_cbit2_u4_x925", "mulNeon_4x4_cbit2_u4_x925"),
            (
                "neonnosha3_cbit2_u1_x925",
                "mulNeonNoSHA3_4x4_cbit2_u1_x925",
            ),
            (
                "neonnosha3_cbit2_u2_x925",
                "mulNeonNoSHA3_4x4_cbit2_u2_x925",
            ),
            (
                "neonnosha3_cbit2_u4_x925",
                "mulNeonNoSHA3_4x4_cbit2_u4_x925",
            ),
        ];
        assert_eq!(variants.len(), want.len(), "the size of the grid");
        for (i, (name, kernel)) in want.iter().enumerate() {
            let v = &variants[i];
            assert_eq!(v.name, *name, "variant {i}");
            assert_eq!(
                v.cbit,
                name.contains("_cbit"),
                "variant {i} is of no family the name does not name"
            );
            let k =
                v.k.as_ref()
                    .expect("a variant of the grid names its kernel");
            assert_eq!(k.name, *kernel, "the kernel of the assembly of {name}");
            assert_eq!(k.mcpu, Some("cortex-x925"), "{name} is lowered for X925");
            assert_eq!(v.model.mcpu, "cortex-x925", "{name} is modeled as X925");
        }
        assert_eq!(variants[0].k.as_ref().unwrap().bytes(), 16);
        assert_eq!(variants[6].k.as_ref().unwrap().bytes(), 64);

        // Both shapes and both GFNI models. The shapes come first, so the variants of one shape are
        // together in the table. Within a shape, the models stand before the knobs of one model.
        let grid = enumerate(&[&GFNI512], &[NAME_4X4, NAME_12X4], search_models("amd64"));
        let variants = &grid.variants;
        assert!(
            grid.skipped.is_empty(),
            "both shapes build a kernel of the family"
        );
        let table: Vec<&Variant> = variants.iter().filter(|v| !v.cbit).collect();
        assert_eq!(table.len(), 16, "the size of the grid");
        let knobs = search_knobs(&GFNI512, SHAPE_4X4.inputs, SHAPE_4X4.outputs);
        for (i, v) in table.iter().enumerate() {
            let want_shape = if i >= 8 { SHAPE_12X4 } else { SHAPE_4X4 };
            let m = &search_models("amd64")[(i / knobs.len()) % search_models("amd64").len()];
            assert_eq!(v.shape, want_shape, "variant {i}");
            assert_eq!(v.model.mcpu, m.mcpu, "variant {i}");
            assert_eq!(
                v.name,
                format!("gfni512_{}_{}", knobs[i % knobs.len()].impl_(), m.short),
                "variant {i}"
            );
        }
    }

    /// The name and the kernel of a coefficient-bit variant of the search name a beta. The greedy
    /// builder of the network charges that beta the fewest operations for. The betas of the committed
    /// shapes follow the same rule. A family whose multiply reads no operand knows no other beta than
    /// 2.
    #[test]
    fn the_beta_of_a_coefficient_bit_variant_is_the_cheap_one() {
        // The two targets of the arithmetic multiply of the arm64 architecture.
        let grid = enumerate(&[&NEON], &[NAME_4X4], &search_models("arm64")[..1]);
        let names: Vec<&str> = grid
            .variants
            .iter()
            .filter(|v| v.cbit)
            .map(|v| v.name.as_str())
            .collect();
        assert_eq!(
            names,
            [
                "neon_cbit2_u1_x925",
                "neon_cbit2_u2_x925",
                "neon_cbit2_u4_x925",
            ],
            "the arithmetic family folds with 2 alone",
        );
        // The affine target of the amd64 architecture, of a shape the generator holds no committed
        // kernel of.
        let grid = enumerate(&[&GFNI512], &[NAME_12X4], &search_models("amd64")[..1]);
        let beta =
            cheapest_beta(12, 4).expect("a beta whose eight powers are a basis of the field");
        let names: Vec<&str> = grid
            .variants
            .iter()
            .filter(|v| v.cbit)
            .map(|v| v.name.as_str())
            .collect();
        for name in &names {
            assert!(
                name.starts_with(&format!("gfni512_cbit{beta}_u")),
                "{name}: the search folded the shape with no cheapest beta",
            );
        }
        assert_eq!(
            names.len(),
            GFNI512.vectors.len(),
            "one kernel per U of the target"
        );
    }

    /// The search leaves out the block loop that reaches the stack of the call of a shape of the
    /// coefficient-bit family. The loop that holds no stack holds every data vector of the setting of the
    /// variant in a register. The words of a label or of a symbol are no register of the target.
    #[test]
    fn the_stack_of_a_block_loop_is_read_as_a_spill() {
        let arm = [
            ("    stp q8, q9, [sp, #-32]!", true),
            ("    ldr q10, [sp, #16]", true),
            ("    eor v8.16b, v9.16b, v10.16b", false),
            ("    b .LBBspill_loop_1", false),
        ];
        for (line, want) in arm {
            assert_eq!(
                spills_to_stack(line, false),
                want,
                "the Arm loop {line:?} is no spill of the registers",
            );
        }
        let intel = [
            ("    vmovdqu64 (%rsp), %zmm1", true),
            ("    vmovdqu64 %zmm1, -64(%rbp)", true),
            ("    vp tern log q%zmm1, %zmm2, %zmm3", false),
            ("    jmp .Lfunc_spill", false),
        ];
        for (line, want) in intel {
            assert_eq!(
                spills_to_stack(line, true),
                want,
                "the x86 loop {line:?} is no spill of the registers",
            );
        }
    }

    /// The two families of a shape are kept apart. The model of the shape may give every variant of the
    /// coefficient-bit family fewer cycles than every variant of the table family. A variant of the
    /// table that stands within the margin of the table family still stands in the run. The machine at
    /// hand is what decides between the two families.
    #[test]
    fn the_model_of_one_family_takes_nothing_from_the_other() {
        let vs = vec![
            modeled_cbit_of("neon_cbit2_u1_x925", "neon_cbit2_u1", 1.0, SHAPE_4X4),
            modeled_of("neon_u1l_x925", "neon_u1l", 10.0, SHAPE_4X4),
            modeled_of("neon_u1l_a725", "neon_u1l", 10.5, SHAPE_4X4),
        ];
        let mut vs = vs;
        keep_variants(&mut vs, SHAPE_4X4, 0.10, 4);
        // The second variant of the setting neon_u1l is no leader of the setting. The variant is no
        // variant of the shape beside the coefficient-bit one. The variant stands in the run because the
        // margin of the keep is that of its own family. The best of that family is 10.0, not the 1.0 of
        // the other family.
        assert_eq!(
            kept_names(&vs),
            ["neon_cbit2_u1_x925", "neon_u1l_x925", "neon_u1l_a725"],
            "the keep of a family takes nothing away from the other",
        );
        for v in &vs {
            assert!(
                v.drop.is_empty(),
                "{} carries the reason {}",
                v.name,
                v.drop
            );
        }
    }

    /// The `--shapes` list of gen, both the default shapes and the command lines it turns down.
    #[test]
    fn the_shape_list_is_read_or_turned_down() {
        let shapes = parse_shapes(&DEFAULT_SEARCH_SHAPES).expect("the default shapes");
        assert_eq!(shapes, [NAME_4X4, NAME_12X4]);
        for list in [
            "", "  ", "4", "4x4x4", "ax4", "0x4", "4x0", "21x4", "4x11", "4x4/", "4x4/u", "4x4/u1",
            "4x4/u1x", "4x4/uh", "4x4/u01h", "4x4/u1h/",
        ] {
            assert!(
                parse_shapes(&[list]).is_err(),
                "--shapes {list:?}: accepted, want turned down"
            );
        }
        assert!(parse_shapes::<&str>(&[]).is_err());
        assert_eq!(
            parse_shapes(&["20x10"]).expect("the widest shape"),
            [SearchShape {
                shape: ShapeDim {
                    inputs: 20,
                    outputs: 10,
                },
                setting: None,
            }]
        );
    }

    /// A shape of the `--shapes` list may name the setting of the two knobs that the enumeration of the
    /// shape is narrowed to. The setting stands behind the slash that separates the beta of the shape
    /// name. The command turns down a shape that names two settings of itself.
    #[test]
    fn a_shape_of_the_list_narrows_itself_to_one_setting() {
        assert_eq!(
            parse_shapes(&["12x4/u1l"]).expect("the setting of a shape"),
            [SearchShape {
                shape: SHAPE_12X4,
                setting: Some(knob(1, false)),
            }]
        );
        // The same shape twice with the same setting is one name of it.
        assert_eq!(
            parse_shapes(&["4x4/u2h", "4x4/u2h"]).expect("the same name twice"),
            [SearchShape {
                shape: SHAPE_4X4,
                setting: Some(knob(2, true)),
            }]
        );
        assert_eq!(
            parse_shapes(&["4x4", "12x4/u1h"]).expect("two shapes of which one is narrowed"),
            [
                NAME_4X4,
                SearchShape {
                    shape: SHAPE_12X4,
                    setting: Some(knob(1, true)),
                }
            ]
        );
        for list in [["12x4/u1l", "12x4/u2l"], ["12x4", "12x4/u1l"]] {
            assert!(
                parse_shapes(&list).is_err(),
                "--shapes {list:?}: accepted, want turned down"
            );
        }
        // Every scheduling model of a narrowed setting is kept, and the model of the shape drops none
        // of them, whatever the cycles it gives them.
        let mut vs = variants_of(SHAPE_4X4, &[12.0, 10.0, 10.5, 11.5]);
        keep_variants(&mut vs, SHAPE_4X4, SEARCH_MARGIN, 1);
        assert_eq!(kept_names(&vs), ["v1"]);
        keep_setting_variants(&mut vs, SHAPE_4X4);
        assert_eq!(kept_names(&vs), ["v0", "v1", "v2", "v3"]);
        assert!(
            vs.iter().all(|v| v.drop.is_empty()),
            "a kept variant names no reason it was dropped"
        );
    }

    /// The filter of the model works on fixed numbers. The search keeps everything within a tenth of the
    /// best modeled cycles of the shape, at most `keep` of those variants. Every other variant says why
    /// the filter took the variant out.
    #[test]
    fn the_model_keeps_what_stands_within_the_margin_of_the_best() {
        // The best of the shape is 10.00, so that the margin of a tenth reaches 11.00: two of them
        // stand within it and two of them do not.
        let mut vs = variants_of(SHAPE_4X4, &[12.0, 10.0, 10.5, 11.5]);
        keep_variants(&mut vs, SHAPE_4X4, SEARCH_MARGIN, 8);
        assert_eq!(kept_names(&vs), ["v1", "v2"]);
        assert!(
            vs[0].drop.starts_with("20 percent over"),
            "v0 at 12.00 cycles: {}",
            vs[0].drop
        );
        assert!(
            vs[3].drop.starts_with("15 percent over"),
            "v3 at 11.50 cycles: {}",
            vs[3].drop
        );

        // Within the margin, but more of them than the keep of the command line. The search writes the
        // fastest of them. The rest say how many variants of the shape ran faster.
        let mut vs = variants_of(SHAPE_4X4, &[10.9, 10.5, 10.0, 10.7]);
        keep_variants(&mut vs, SHAPE_4X4, SEARCH_MARGIN, 3);
        assert_eq!(kept_names(&vs), ["v1", "v2", "v3"]);
        assert!(vs[0].drop.contains("within the margin"), "{}", vs[0].drop);
        assert!(vs[0].drop.contains("3 variants"), "{}", vs[0].drop);

        // A tie between two of them at the same number of cycles is decided on the name, so that the
        // same run of gen writes the same variants twice.
        let mut vs = variants_of(SHAPE_4X4, &[10.0, 10.0]);
        vs[0].name = "zzz".to_string();
        vs[1].name = "aaa".to_string();
        keep_variants(&mut vs, SHAPE_4X4, SEARCH_MARGIN, 1);
        assert_eq!(
            kept_names(&vs),
            ["aaa"],
            "a tie kept the wrong one of the pair"
        );

        // A variant that never reached the model is neither the best of the shape nor one of the kept.
        let mut vs = variants_of(SHAPE_4X4, &[1.0, 10.0]);
        vs[0].drop = "llvm-mca: no instructions".to_string();
        vs[0].cycles = 0.0;
        keep_variants(&mut vs, SHAPE_4X4, SEARCH_MARGIN, 8);
        assert_eq!(kept_names(&vs), ["v1"]);
        assert_eq!(
            vs[0].drop, "llvm-mca: no instructions",
            "the reason of the one that failed was rewritten"
        );

        // A variant of no modeled cycles is no best of the shape, even where the model wrote no
        // reason for it.
        let mut vs = variants_of(SHAPE_4X4, &[0.0, 10.0]);
        keep_variants(&mut vs, SHAPE_4X4, SEARCH_MARGIN, 8);
        assert_eq!(kept_names(&vs), ["v1"]);
        assert!(
            !vs[0].drop.is_empty(),
            "the variant of no cycles was left without a reason"
        );

        // Where none of them reached the model none is kept, and every one of them keeps its own
        // reason.
        let mut vs = variants_of(SHAPE_4X4, &[0.0, 0.0]);
        vs[0].drop = "no block loop".to_string();
        keep_variants(&mut vs, SHAPE_4X4, SEARCH_MARGIN, 8);
        assert!(kept_names(&vs).is_empty(), "none reached the model");
        assert_eq!(vs[0].drop, "no block loop");
        assert!(!vs[1].drop.is_empty(), "the second said nothing");

        // The variants of another shape are left as they were.
        let mut vs = variants_of(SHAPE_4X4, &[10.0]);
        vs.push(modeled("other", 1.0, SHAPE_12X4));
        keep_variants(&mut vs, SHAPE_4X4, SEARCH_MARGIN, 8);
        assert_eq!(kept_names(&vs), ["v0"], "only the shape at hand was judged");
        assert!(!vs[1].kept && vs[1].drop.is_empty(), "the other shape");
    }

    /// The variants of one shape of the grid of the search. Each variant carries a name of the table,
    /// one setting of the two knobs of one target, and the cycles the loop of the variant reached.
    fn grid_of(rows: &[(&str, &str, f64)]) -> Vec<Variant> {
        rows.iter()
            .map(|(name, setting, cycles)| modeled_of(name, setting, *cycles, SHAPE_4X4))
            .collect()
    }

    /// The grid of the two NEON targets: three settings of the two knobs of one target, two settings of
    /// the other, and two scheduling models of each setting. The name of a variant and the setting of
    /// the variant are those enumerate gives the variant.
    const SEARCH_GRID: &[(&str, &str, f64)] = &[
        ("neon_u1h_x925", "neon_u1h", 10.0),
        ("neon_u1h_a725", "neon_u1h", 10.2),
        ("neon_u2h_x925", "neon_u2h", 20.0),
        ("neon_u2h_a725", "neon_u2h", 20.4),
        ("neon_u4h_x925", "neon_u4h", 10.9),
        ("neon_u4h_a725", "neon_u4h", 12.0),
        ("neonnosha3_u1h_x925", "neonnosha3_u1h", 11.0),
        ("neonnosha3_u1h_a725", "neonnosha3_u1h", 11.4),
        ("neonnosha3_u2h_x925", "neonnosha3_u2h", 30.0),
        ("neonnosha3_u2h_a725", "neonnosha3_u2h", 31.0),
    ];

    /// The search keeps the leader of every setting of every target of the shape, whatever the margin
    /// says. The margin and the keep of the command line decide the variants beside the leader.
    #[test]
    fn every_setting_of_a_shape_keeps_its_fastest_variant() {
        // The best of the shape is 10.00, so the margin of a tenth reaches 11.00. Two settings of the
        // NEON target stand far outside the margin and are kept all the same. A shape is timed only on
        // the settings that the search wrote for the shape.
        let mut vs = grid_of(SEARCH_GRID);
        keep_variants(&mut vs, SHAPE_4X4, SEARCH_MARGIN, 8);
        assert_eq!(
            kept_names(&vs),
            [
                "neon_u1h_x925",
                "neon_u1h_a725",
                "neon_u2h_x925",
                "neon_u4h_x925",
                "neonnosha3_u1h_x925",
                "neonnosha3_u2h_x925",
            ],
            "the kept variants of the grid"
        );
        // Of the two settings that stand outside the margin, the model keeps the leader of each setting.
        // For the other variant of such a setting, the model names how far the variant stands from the
        // best modeled cycles of the shape.
        assert!(
            vs[3].drop.starts_with("104 percent over"),
            "the second variant of neon_u2h: {}",
            vs[3].drop
        );
        assert!(
            vs[5].drop.starts_with("20 percent over"),
            "the second variant of neon_u4h: {}",
            vs[5].drop
        );
        assert!(
            vs[7].drop.starts_with("14 percent over"),
            "the second variant of neonnosha3_u1h: {}",
            vs[7].drop
        );
        assert!(
            vs[9].drop.starts_with("210 percent over"),
            "the second variant of neonnosha3_u2h: {}",
            vs[9].drop
        );

        // The keep of the command line takes the further variant of the best setting away. The leader
        // of every other setting stays kept, whatever the keep says.
        let mut vs = grid_of(SEARCH_GRID);
        keep_variants(&mut vs, SHAPE_4X4, SEARCH_MARGIN, 1);
        assert_eq!(
            kept_names(&vs),
            [
                "neon_u1h_x925",
                "neon_u2h_x925",
                "neon_u4h_x925",
                "neonnosha3_u1h_x925",
                "neonnosha3_u2h_x925",
            ],
            "the leaders of the settings of the shape, with the keep of one"
        );
        assert!(
            vs[1].drop.contains("within the margin"),
            "the second variant of the best setting: {}",
            vs[1].drop
        );

        // Two variants of one setting stand at the same number of cycles. The name decides which of the
        // two leads, so the same run of gen keeps the same variant twice.
        let mut vs = grid_of(&[
            ("neon_u2h_zz", "neon_u2h", 12.0),
            ("neon_u2h_aa", "neon_u2h", 12.0),
            ("neon_u1h_aa", "neon_u1h", 10.0),
        ]);
        keep_variants(&mut vs, SHAPE_4X4, SEARCH_MARGIN, 8);
        assert_eq!(
            kept_names(&vs),
            ["neon_u2h_aa", "neon_u1h_aa"],
            "a tie between the variants of one setting"
        );
    }

    /// The summary of a run of llvm-mca over one block loop of a kernel. The numbers are those of the
    /// run of the GFNI kernel of 4 inputs on 4 outputs at 20 iterations.
    const MCA_OUT: &str = "
           Iterations:             20
           Total Cycles:           348.00
           Total Uops:             1717
           IPC:                    4.934
";

    /// The cycles of one pass through the loop come out of the summary. Where the summary names no
    /// iteration count, the count of the command line is used. A summary of no cycles is turned down.
    #[test]
    fn the_summary_of_a_run_gives_the_cycles_of_one_pass() {
        assert_eq!(mca_summary(MCA_OUT, 20).expect("the summary above"), 17.4);
        let without = MCA_OUT.replace("Iterations:             20", "Iterations:  x");
        assert_eq!(
            mca_summary(&without, 4).expect("the summary of no iterations"),
            87.0,
            "348 cycles over the 4 iterations asked for"
        );
        assert!(
            mca_summary("Iterations: 20\nIPC: 0\n", 20).is_err(),
            "a summary of no cycles was accepted"
        );
    }

    /// The listing llc writes of a kernel. The listing holds the prologue that reads the coefficients
    /// out of the matrix and the block loop that one pass through the shard runs. The listing holds a
    /// forward branch of the prologue into that loop and the end of the function.
    const LISTING_SAMPLE: &str = r"	.text
	.globl	mulGFNI_4x4_64_mlir_u1h_spr
	.p2align	4, 0x90
mulGFNI_4x4_64_mlir_u1h_spr:
	push	rbx
	vpbroadcastq	(%rdi), %zmm0
	vpbroadcastq	0x8(%rdi), %zmm1
	shr	$6, %r8
	je	.LBB0_2
	.p2align	4, 0x90
.LBB0_1:
	vgf2p8affineqb	%zmm0, (%rsi), %zmm2
	vpxor	%zmm2, %zmm3, %zmm3
	vpcmov	%zmm4, %zmm5, %zmm6, %zmm7
.LBB0_2:
	add	$1, %rbx
	cmp	$2, %rbx
	jne	.LBB0_1
	vmovdqu64	%zmm3, (%rdx)
	pop	rbx
	ret
.Lfunc_end0:
	.size	mulGFNI_4x4_64_mlir_u1h_spr, .Lfunc_end0-mulGFNI_4x4_64_mlir_u1h_spr
";

    /// The block loop of a listing runs between the label a backward branch returns to and that branch.
    /// Of the loops of the function, the widest one is the block loop. The result holds the counted
    /// instructions, with the labels, the alignment and the comments of the loop left out.
    #[test]
    fn the_block_loop_is_the_widest_loop_of_the_function() {
        let (loop_text, insns) =
            block_loop(LISTING_SAMPLE, "mulGFNI_4x4_64_mlir_u1h_spr").expect("the listing above");
        assert_eq!(insns, 6, "the instructions of the loop:\n{loop_text}");
        let lines: Vec<&str> = loop_text.split('\n').collect();
        assert_eq!(
            lines[0], "\tvgf2p8affineqb\t%zmm0, (%rsi), %zmm2",
            "the loop does not start at the label of the backward branch"
        );
        assert_eq!(
            *lines.last().expect("a loop of at least one line"),
            "\tjne\t.LBB0_1",
            "the loop does not end at its backward branch"
        );
        for out in ["vpbroadcastq", ".p2align", "pop"] {
            assert!(
                !loop_text.contains(out),
                "the loop holds {out:?}, which is no part of it:\n{loop_text}"
            );
        }
        assert!(
            block_loop(LISTING_SAMPLE, "mulNeon_4x4_mlir_u1h").is_err(),
            "a function the listing does not hold was accepted"
        );
        assert!(
            block_loop("foo:\n\tret\n.Lfunc_end0:\n", "foo").is_err(),
            "a function of no loop was accepted"
        );
    }

    /// The output of a run of the benchmark of the search on two kinds of cores. The file holds the
    /// lines the run script writes before it names a core. A core line opens each section of the file.
    /// The file holds every variant of a shape at both shard sizes, three runs of each variant on the
    /// wide core and one run on the small one.
    const BENCH_SEARCH_CORES: &str = r"goos: linux
goarch: arm64
pkg: github.com/klauspost/reedsolomon
cpu: ARMv8.8 Neoverse-V2 (?)
== core 8
BenchmarkGF256Search/4x4/base/4096-8           	 1456230	      812.4 ns/op	20672.10 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/base/4096-8           	 1456240	      815.1 ns/op	20603.40 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/base/4096-8           	 1456250	      818.0 ns/op	20531.20 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/neon_u2h_x925/4096-8  	 1490000	      788.0 ns/op	21303.10 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/neon_u2h_x925/4096-8  	 1490010	      790.0 ns/op	21249.50 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/neon_u2h_x925/4096-8  	 1490020	      792.0 ns/op	21196.00 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/base/87360-8          	  222220	    14870.0 ns/op	18694.30 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/base/87360-8          	  222230	    14900.0 ns/op	18656.50 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/base/87360-8          	  222240	    14950.0 ns/op	18593.80 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/neon_u2h_x925/87360-8 	  232300	    14210.0 ns/op	19560.10 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/neon_u2h_x925/87360-8 	  232310	    14220.0 ns/op	19546.40 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/neon_u2h_x925/87360-8 	  232320	    14230.0 ns/op	19532.70 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/12x4/base/87360-8         	  120000	    28500.0 ns/op	19469.60 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/12x4/base/87360-8         	  120010	    28520.0 ns/op	19455.90 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/12x4/neon_u1l_x925/87360-8	  121000	    28400.0 ns/op	19538.20 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/12x4/neon_u1l_x925/87360-8	  121010	    28450.0 ns/op	19504.10 MB/s	       0 B/op	       0 allocs/op
== core 2
BenchmarkGF256Search/4x4/base/4096-2           	 1200000	      987.0 ns/op	17014.20 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/neon_u2h_x925/4096-2  	 1210000	      980.0 ns/op	17136.00 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/base/87360-2          	  180000	    16000.0 ns/op	17367.40 MB/s	       0 B/op	       0 allocs/op
BenchmarkGF256Search/4x4/neon_u2h_x925/87360-2 	  181000	    15950.0 ns/op	17421.70 MB/s	       0 B/op	       0 allocs/op
PASS
ok  	github.com/klauspost/reedsolomon	55.123s
";

    /// The output of the run script of a machine is cut into sections. The lines the script writes
    /// before it names a core are none of the file. Every core line opens one section.
    #[test]
    fn a_core_line_opens_a_section_of_the_benchmark_file() {
        let sections = parse_bench_sections(BENCH_SEARCH_CORES);
        assert_eq!(sections.len(), 2, "the sections of the file");
        assert_eq!(cores_of(&sections), ["8", "2"]);
        assert_eq!(sections[0].runs.len(), 16, "the runs of core 8");
        assert_eq!(sections[1].runs.len(), 4, "the runs of core 2");
        // Where both core lines are cut away, all of the runs are one section of the nameless core. The
        // output of a plain go test -bench of the package names no core at all.
        let none = BENCH_SEARCH_CORES
            .replace("== core 8\n", "")
            .replace("== core 2\n", "");
        let one = parse_bench_sections(&none);
        assert_eq!(one.len(), 1, "the file of no core line");
        assert_eq!(one[0].core, "");
        assert_eq!(one[0].runs.len(), 20, "the runs of the nameless core");
        assert!(
            parse_bench_sections(
                "BenchmarkGF256Kernel/4x4/mlir/4096-8\t1000\t1.0 ns/op\t100.00 MB/s\n"
            )
            .is_empty(),
            "a file of no benchmark of the search"
        );
    }

    /// The name a benchmark line of the search printed, and the names of nothing else.
    #[test]
    fn the_name_of_a_benchmark_of_the_search_is_read() {
        let name = parse_search_bench("BenchmarkGF256Search/12x4/neon_u2l_x925/87360")
            .expect("the name of a benchmark of the search");
        assert_eq!(name.shape, SHAPE_12X4);
        assert_eq!(name.variant, "neon_u2l_x925");
        assert_eq!(name.size, 87360);
        assert_eq!(
            name.string(),
            "BenchmarkGF256Search/12x4/neon_u2l_x925/87360"
        );
        for bad in [
            "BenchmarkGF256Kernel/4x4/mlir/4096",
            "BenchmarkGF256Search/4x4/4096",
            "BenchmarkGF256Search/4x4//4096",
            "BenchmarkGF256Search/4x4/base/0",
            "BenchmarkGF256Search/4x4/base/x",
            "BenchmarkGF256Search/4x4x4/base/4096",
            "BenchmarkGF256SearchBench/4x4/base/4096",
        ] {
            assert!(
                parse_search_bench(bad).is_none(),
                "{bad:?}: read as a benchmark of the search"
            );
        }
        // The benchmark that times the variants at the sizes of the block of the shape names the same
        // runs. pick reads those runs the way pick reads the runs of the benchmark above.
        let block = parse_search_bench("BenchmarkGF256SearchBlock/8x4/neon_cbit2_u1_x925/131072")
            .expect("the name of a benchmark of the block of the shape");
        assert_eq!(block.shape, SHAPE_8X4);
        assert_eq!(block.variant, "neon_cbit2_u1_x925");
        assert_eq!(block.size, 131072);
        assert!(is_search_bench("BenchmarkGF256SearchBlock/8x4/base/4096"));
        assert!(!is_search_bench("BenchmarkGF256Kernel/4x4/mlir/4096"));
    }

    /// The benchmark lines of one section gathered into its shapes, its variants and the sizes of the
    /// shards it timed.
    #[test]
    fn the_lines_of_a_section_gather_into_shapes_variants_and_sizes() {
        let sections = parse_bench_sections(BENCH_SEARCH_CORES);
        let shapes = shape_runs_of(&sections[0].runs).expect("core 8");
        assert_eq!(shapes.len(), 2, "the shapes of core 8");
        assert_eq!(shapes[0].shape, SHAPE_4X4);
        assert_eq!(shapes[1].shape, SHAPE_12X4);
        assert_eq!(
            variant_names(&shapes[0]),
            [SEARCH_BASE, "neon_u2h_x925"],
            "the variants of 4x4"
        );
        assert_eq!(shapes[0].sizes, [4096, 87360]);
        // The 12x4 of the file was timed at the large shard alone.
        assert_eq!(shapes[1].sizes, [87360]);
        let base = shapes[0].find(SEARCH_BASE).expect("the base of 4x4");
        let stats = bench_stats(base.at(87360));
        let of = format!(
            "{} runs, median {}, smallest {}, largest {}",
            stats.runs, stats.median, stats.min, stats.max
        );
        assert_eq!(stats.runs, 3, "{of}");
        assert_eq!(stats.median, 18656.50, "{of}");
        assert_eq!(stats.min, 18593.80, "{of}");
        assert_eq!(stats.max, 18694.30, "{of}");
        assert!(
            shapes[0].find("neon_u4l_nv2").is_none(),
            "a variant the file never named was found"
        );
        assert!(
            shape_runs_of(&[]).is_err(),
            "a file of no benchmark of the search was read"
        );
    }

    /// The variant that runs fastest at the largest shard size wins.
    #[test]
    fn the_fastest_variant_at_the_largest_size_wins_its_shape() {
        let sh = ShapeRuns {
            shape: SHAPE_12X4,
            sizes: vec![4096, 87360],
            variants: vec![
                VariantRuns {
                    variant: SEARCH_BASE.to_string(),
                    runs: runs_at(&[
                        (4096, &[20672.10, 20603.40, 20531.20]),
                        (87360, &[18694.30, 18656.50, 18593.80]),
                    ]),
                },
                VariantRuns {
                    variant: "neon_u2h_x925".to_string(),
                    runs: runs_at(&[
                        (4096, &[21303.10, 21249.50, 21196.00]),
                        (87360, &[19560.10, 19546.40, 19532.70]),
                    ]),
                },
            ],
        };
        let (winner, why) = pick_shape(&sh).expect("the runs above");
        assert_eq!(winner, "neon_u2h_x925", "{why}");
        assert!(why.contains("wins"), "the line of the decision: {why}");
    }

    /// The winner of a shape is decided among the variants of the table and the base. The fastest
    /// variant of the coefficient-bit family is reported beside the winner at every size, with the
    /// median of that variant over the median of the table variant. A coefficient-bit variant codes one
    /// matrix alone, so it never wins the shape.
    #[test]
    fn the_best_of_each_family_is_reported_beside_the_winner() {
        let sh = ShapeRuns {
            shape: SHAPE_12X4,
            sizes: vec![4096, 131072],
            variants: vec![
                VariantRuns {
                    variant: SEARCH_BASE.to_string(),
                    runs: runs_at(&[
                        (4096, &[202.0, 201.0, 200.0]),
                        (131072, &[182.0, 181.0, 180.0]),
                    ]),
                },
                VariantRuns {
                    variant: "neon_u2l_x925".to_string(),
                    runs: runs_at(&[
                        (4096, &[122.0, 121.0, 120.0]),
                        (131072, &[112.0, 111.0, 110.0]),
                    ]),
                },
                VariantRuns {
                    variant: "neon_cbit2_u1_x925".to_string(),
                    runs: runs_at(&[
                        (4096, &[152.0, 151.0, 150.0]),
                        (131072, &[123.0, 122.0, 121.0]),
                    ]),
                },
            ],
        };
        let (winner, why) = pick_shape(&sh).expect("the runs above");
        assert_eq!(winner, SEARCH_BASE, "{why}");
        // The pair the table of the two families prints: the base stands in the column of the table,
        // because that is the family its coding belongs to for the comparison.
        let table_of = |size| best_of_family(&sh, size, false).map(|(n, s)| (n, s.median));
        let cbit_of = |size| best_of_family(&sh, size, true).map(|(n, s)| (n, s.median));
        assert_eq!(
            table_of(4096),
            Some((SEARCH_BASE.to_string(), 201.0)),
            "the table family of the short call",
        );
        assert_eq!(
            cbit_of(4096),
            Some(("neon_cbit2_u1_x925".to_string(), 151.0)),
            "the family of the short call",
        );
        assert_eq!(
            table_of(131072),
            Some((SEARCH_BASE.to_string(), 181.0)),
            "the table family of the shard",
        );
        assert_eq!(
            cbit_of(131072),
            Some(("neon_cbit2_u1_x925".to_string(), 122.0)),
            "the family of the shard",
        );
        let mut vs = vec![
            VariantRuns {
                variant: "neon_cbit2_u2_x925".to_string(),
                runs: runs_at(&[(131072, &[123.0, 122.0, 121.0])]),
            },
            VariantRuns {
                variant: "neon_cbit2_u4_x925".to_string(),
                runs: runs_at(&[(131072, &[123.0, 122.0, 121.0])]),
            },
        ];
        // Two of them tie: the name decides, which is the same answer whichever order the file named
        // them in.
        vs.reverse();
        let sh2 = ShapeRuns {
            shape: SHAPE_12X4,
            sizes: vec![131072],
            variants: vs,
        };
        assert_eq!(
            best_of_family(&sh2, 131072, true).map(|(n, _)| n),
            Some("neon_cbit2_u2_x925".to_string()),
            "the name of a tie breaks it",
        );
        assert!(
            best_of_family(&sh2, 4096, true).is_none(),
            "a size the file never timed names no variant",
        );
    }

    /// The base where no variant of the search proved itself: where one of them ran as slowly as the
    /// base once, and where two of them tie at the top.
    #[test]
    fn the_base_keeps_a_shape_no_variant_proved_faster_at() {
        // The variant of the search has the highest median at 87360, but one run of the variant stands
        // below the median of the base there. The variant has not proven that it is the faster.
        let mut sh = ShapeRuns {
            shape: SHAPE_4X4,
            sizes: vec![4096, 87360],
            variants: vec![
                VariantRuns {
                    variant: SEARCH_BASE.to_string(),
                    runs: runs_at(&[
                        (4096, &[20672.10, 20603.40, 20531.20]),
                        (87360, &[18694.30, 18656.50, 18593.80]),
                    ]),
                },
                VariantRuns {
                    variant: "neon_u2h_x925".to_string(),
                    runs: runs_at(&[
                        (4096, &[21303.10, 21249.50, 21196.00]),
                        (87360, &[19600.00, 19000.00, 18600.00]),
                    ]),
                },
            ],
        };
        let (winner, why) = pick_shape(&sh).expect("the runs above");
        assert_eq!(winner, SEARCH_BASE, "{why}");
        assert!(why.contains("stays"), "the line of the decision: {why}");

        // The same variant of the search, of runs that all stand above the base, wins on its own.
        sh.variants[1]
            .runs
            .insert(87360, vec![19560.10, 19546.40, 19532.70]);
        let (winner, _) = pick_shape(&sh).expect("the runs above the base");
        assert_eq!(winner, "neon_u2h_x925", "of runs above the base");

        // Two of them at the same median: neither of them has beaten the other, and the base keeps
        // the shape.
        sh.variants.push(VariantRuns {
            variant: "neon_u2l_a725".to_string(),
            runs: runs_at(&[
                (4096, &[21000.00]),
                (87360, &[19546.40, 19546.40, 19546.40]),
            ]),
        });
        let (winner, _) = pick_shape(&sh).expect("a tie between two of them");
        assert_eq!(winner, SEARCH_BASE, "a tie between two of them");

        // A file that holds no base times nothing against anything, and a shape of no size decides
        // nothing.
        let no_base = ShapeRuns {
            shape: SHAPE_4X4,
            sizes: vec![4096],
            variants: vec![VariantRuns {
                variant: "neon_u2h_x925".to_string(),
                runs: runs_at(&[(4096, &[1.0])]),
            }],
        };
        assert!(
            pick_shape(&no_base).is_err(),
            "a shape of no base was decided"
        );
        let no_size = ShapeRuns {
            shape: SHAPE_4X4,
            sizes: Vec::new(),
            variants: Vec::new(),
        };
        assert!(
            pick_shape(&no_size).is_err(),
            "a shape of no timed size was decided"
        );
    }

    /// The table of an architecture for the variants a search kept. The table is Go with the shapes. Each
    /// shape names the kernel, the block bytes, the coefficient form and the CPU gate of every variant
    /// gen kept for the shape.
    #[test]
    fn the_table_of_an_architecture_names_the_variants_gen_kept() {
        let models = search_models("amd64");
        let amd = vec![
            kept(
                SHAPE_4X4,
                "gfni512_u1h_spr",
                Kernel::new_form(&GFNI512, 4, 4, 1, true, "spr", false),
                &models[0],
            ),
            kept(
                SHAPE_12X4,
                "gfni512_u2l_znver4",
                Kernel::new_form(&GFNI512, 12, 4, 2, false, "znver4", false),
                &models[1],
            ),
        ];
        let text =
            String::from_utf8(search_test_file("amd64", &refs(&amd)).expect("the table of amd64"))
                .expect("the table of UTF-8");
        for want in [
            format!("//go:build {SEARCH_TAG} && {BUILD_LINE}"),
            "var searchShapes = []gf256SearchShape{".to_string(),
            "name:    \"4x4\",".to_string(),
            "inputs:  4,".to_string(),
            "outputs: 4,".to_string(),
            "name:    \"12x4\",".to_string(),
            "inputs:  12,".to_string(),
            "variants: []gf256SearchVariant{".to_string(),
            // A GFNI variant names no vector length: its kernel reads the word of a coefficient.
            "{name: \"gfni512_u1h_spr\", bytes: 64, nibble: 0, ready: func() bool { return cpuGfni512 }, kernel: mulGFNI_4x4_64_mlir_u1h_spr},".to_string(),
            "{name: \"gfni512_u2l_znver4\", bytes: 128, nibble: 0, ready: func() bool { return cpuGfni512 }, kernel: mulGFNI_12x4_64_mlir_u2l_znver4},".to_string(),
        ] {
            assert!(
                text.contains(&want),
                "the table of amd64 holds no {want}"
            );
        }
        assert!(
            extra_args(&text).is_empty(),
            "a Sprintf of the wrong arguments: {}",
            extra_args(&text)
        );

        let arm = vec![
            kept(
                SHAPE_4X4,
                "neon_u2l_nv2",
                Kernel::new_form(&NEON, 4, 4, 2, false, "nv2", false),
                &ARM64_MODELS[2],
            ),
            kept(
                SHAPE_4X4,
                "neonnosha3_u2l_nv2",
                Kernel::new_form(&NEON_NOSHA3, 4, 4, 2, false, "nv2", false),
                &ARM64_MODELS[2],
            ),
            kept(
                SHAPE_12X4,
                "neon_u2l_nv2",
                Kernel::new_form(&NEON, 12, 4, 2, false, "nv2", false),
                &ARM64_MODELS[2],
            ),
        ];
        let text = String::from_utf8(
            search_test_file("arm64", &refs(&arm)).expect("the table of the NEON variants"),
        )
        .expect("the table of UTF-8");
        for want in [
            // A NEON variant names the vector length that the nibble blocks of the variant are built at,
            // and the SHA3 gate of the target of the variant. The target with no SHA3 needs no gate
            // beyond NEON itself.
            "{name: \"neon_u2l_nv2\", bytes: 32, nibble: gf256NeonVector, ready: func() bool { return cpuSHA3 }, kernel: mulNeon_4x4_mlir_u2l_nv2},".to_string(),
            "{name: \"neonnosha3_u2l_nv2\", bytes: 32, nibble: gf256NeonVector, kernel: mulNeonNoSHA3_4x4_mlir_u2l_nv2},".to_string(),
            "{name: \"neon_u2l_nv2\", bytes: 32, nibble: gf256NeonVector, ready: func() bool { return cpuSHA3 }, kernel: mulNeon_12x4_mlir_u2l_nv2},".to_string(),
        ] {
            assert!(text.contains(&want), "the table of arm64 holds no {want}");
        }
        assert!(
            !text.contains("mulGFNI"),
            "the table of arm64 holds a kernel of amd64"
        );
        assert!(
            extra_args(&text).is_empty(),
            "a Sprintf of the wrong arguments: {}",
            extra_args(&text)
        );
        // The files of both architectures are named for the one they run on, which is what keeps them
        // out of the build of the other.
        let names = search_file_names("arm64");
        assert_eq!(
            names,
            [
                format!("{SEARCH_STEM}arm64.s"),
                format!("{SEARCH_STEM}arm64.go"),
                format!("{SEARCH_STEM}arm64_test.go"),
            ],
        );
    }

    /// Checks the line the table of the search writes for one kernel of every target. The line holds the
    /// bytes one iteration of the block loop covers and the form of the coefficient argument the target
    /// reads. The line holds the gate of the CPU features of the target. The coefficient form and the CPU
    /// gate come from the target, so the line of each target is pinned here. A target that names no gate
    /// is written without the `ready` field.
    #[test]
    fn the_line_of_every_target_names_its_coefficient_form_and_its_gate() {
        let want = [
            "{name: \"dump\", bytes: 64, nibble: 0, ready: func() bool { return cpuGfni512 }, kernel: mulGFNI_4x4_64_mlir_u1h},",
            "{name: \"dump\", bytes: 32, nibble: 0, ready: func() bool { return cpuGfni256 }, kernel: mulGFNI256_4x4_32_mlir_u1h},",
            "{name: \"dump\", bytes: 32, nibble: gf256Avx2Vector, ready: func() bool { return cpuAvx2 }, kernel: mulAvx2_4x4_mlir_u1h},",
            "{name: \"dump\", bytes: 64, nibble: gf256Avx512BWVector, ready: func() bool { return cpuAvx512BW }, kernel: mulAvx512BW_4x4_mlir_u1h},",
            "{name: \"dump\", bytes: 16, nibble: gf256NeonVector, ready: func() bool { return cpuSHA3 }, kernel: mulNeon_4x4_mlir_u1h},",
            "{name: \"dump\", bytes: 16, nibble: gf256NeonVector, kernel: mulNeonNoSHA3_4x4_mlir_u1h},",
            "{name: \"dump\", bytes: 32, nibble: gf256NeonVector, ready: func() bool { return cpuSVE256 }, kernel: mulSve256_4x4_mlir_u1h},",
        ];
        assert_eq!(KERNEL_TARGETS.len(), want.len(), "the count of targets");
        for (t, want) in KERNEL_TARGETS.iter().zip(want) {
            assert_eq!(
                print_variant_of(t),
                want,
                "the line of the table of {} is not the one the harness reads",
                t.name
            );
        }
    }

    /// The one line of the table of an architecture that the search writes for a kernel of `t`. The
    /// kernel is of the shape 4x4, at one data vector per iteration, with the coefficients read before
    /// the block loop.
    fn print_variant_of(t: &'static Target) -> String {
        let model = &search_models(t.goarch)[0];
        let k = Kernel::new_form(t, 4, 4, 1, true, "", false);
        variant_of(&kept(SHAPE_4X4, "dump", k, model))
    }

    /// The kernel and the line of the table that the search builds of a shape the generator holds no
    /// committed coefficient-bit kernel of. The beta of the arithmetic family is 2. The name of the
    /// kernel carries that beta and the model the kernel was lowered for. The line of the table names the
    /// family in place of the form of a coefficient argument, which the kernel of the family reads no
    /// part of.
    #[test]
    fn the_line_of_a_coefficient_bit_variant_names_the_family() {
        let f = CBIT_FAMILIES
            .iter()
            .find(|f| f.t.name == NEON.name)
            .expect("the coefficient-bit family of the NEON target");
        let (spec, net) =
            cbit_search_net(4, 4, f).expect("the network of 4x4 of the arithmetic family");
        assert_eq!(
            spec.betas,
            vec![2; 4],
            "a family whose multiply reads no operand folds with 2 alone",
        );
        let k = cbit_kernel(f, &spec, 2, false, &net, Some(&search_models("arm64")[0]));
        assert_eq!(
            k.name, "mulNeon_4x4_cbit2_u2_x925",
            "the kernel of the variant names its beta, its U and its model",
        );
        let doc = k.doc.join(" ");
        assert!(
            doc.contains("the default parity rows of the shape"),
            "the comment of a shape the generator holds no table of names the rows it codes: {:?}",
            k.doc,
        );
        let mut v = kept(
            SHAPE_4X4,
            "neon_cbit2_u2_x925",
            k,
            &search_models("arm64")[0],
        );
        v.cbit = true;
        assert_eq!(
            variant_of(&v),
            "{name: \"neon_cbit2_u2_x925\", bytes: 32, cbit: true, ready: func() bool { return cpuSHA3 }, kernel: mulNeon_4x4_cbit2_u2_x925},",
            "the line of the table of the search",
        );
    }

    /// A kept variant: its shape, the name of the table, the kernel gen lowered for it and the
    /// scheduling model its block loop was modeled in.
    fn kept(sh: ShapeDim, name: &str, k: Kernel, m: &'static SearchModel) -> Variant {
        let setting = format!("{}_{}", k.target.name, k.impl_());
        Variant {
            k: Some(k),
            model: m,
            shape: sh,
            name: name.to_string(),
            setting,
            insns: 0,
            cycles: 0.0,
            kept: true,
            drop: String::new(),
            s: String::new(),
            decl: String::new(),
            cbit: false,
        }
    }

    /// The references a write of the files takes.
    fn refs(vs: &[Variant]) -> Vec<&Variant> {
        vs.iter().collect()
    }

    /// The keep the command line shows as its default is the keep the search works with.
    #[test]
    fn the_keep_of_the_command_line_default_is_that_of_the_search() {
        assert_eq!(SEARCH_DEFAULT_KEEP_TEXT, SEARCH_DEFAULT_KEEP.to_string());
    }
}
