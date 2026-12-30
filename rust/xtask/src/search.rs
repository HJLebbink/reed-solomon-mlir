//! The parts `gen`, `pick` and `clean` of the command `search`: the fastest kernel variant of a shape on the machine
//! at hand. docs/xtask.md describes how they fit together.
//!
//! `gen` lowers every variant of a shape, ranks the block loops with `llvm-mca`, and writes those worth timing into the
//! Go package under a build tag. `galois_gf256_search_test.go` of the package tests and times them, and `pick` reads
//! the output.

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::LazyLock;

use clap::ValueEnum;
use regex::Regex;

use crate::bench::{Stats, cells, parse_bench_output, print_rows, stats};
use crate::cbit::{CbitShape, cbit_kernel, cbit_kernel_names, cheapest_beta, greedy_net};
use crate::cli::Out;
use crate::extract::block_loop;
use crate::goasm::{BUILD_LINE, head, pair};
use crate::kernels::{
    AMD64, ARM64, Arch, Form, KERNEL_TARGETS, Kernel, Knob, Model, Shape, settings, table_kernel,
    table_kernels,
};
use crate::lower::{Code, Lowering, Places, par_map};
use crate::work::package_dir;

/// The command that the generated files name in their first line.
const GENERATOR: &str = "xtask search gen of github.com/HJLebbink/reed-solomon-mlir";

/// The iterations that `llvm-mca` models, enough to hide the start and the end of the run.
const ITERATIONS: usize = 20;

/// A variant within this share of the best modeled cycles may be worth timing.
const MARGIN: f64 = 0.10;

/// The architecture of a run of `gen`.
#[derive(Clone, Copy, ValueEnum)]
enum ArchName {
    Amd64,
    Arm64,
}

/// A shape to search, and the one setting of the table kernels that the name may narrow it to, as `12x4/u1l`.
#[derive(Clone, Copy, PartialEq, Debug)]
struct SearchShape {
    shape: Shape,
    setting: Option<Knob>,
}

impl SearchShape {
    fn parse(text: &str) -> Result<SearchShape, String> {
        let (counts, setting) = match text.split_once('/') {
            Some((counts, knob)) => {
                let knob = Knob::parse(knob)
                    .ok_or("the setting after the slash is not one such as u1l")?;
                (counts, Some(knob))
            }
            None => (text, None),
        };
        let shape = Shape::parse(counts).ok_or("a shape is written as 12x4")?;
        if !(1..=20).contains(&shape.inputs) || !(1..=10).contains(&shape.outputs) {
            return Err("a shape has 1 to 20 inputs and 1 to 10 outputs".into());
        }
        Ok(SearchShape { shape, setting })
    }
}

/// The part `gen`.
#[derive(clap::Args)]
pub(crate) struct SearchGenCmd {
    /// The architecture whose variants to lower
    #[arg(long)]
    arch: ArchName,
    /// The shapes, such as 12x4, or 12x4/u1l for one setting
    #[arg(long, value_name = "LIST", value_delimiter = ',', default_values = ["4x4", "12x4"], value_parser = SearchShape::parse)]
    shapes: Vec<SearchShape>,
    /// The CPU that llvm-mca models [default: the one of the first target]
    #[arg(long, value_name = "CPU")]
    mca_cpu: Option<String>,
    /// The most variants per shape and family that the model alone keeps
    #[arg(long, value_name = "N", default_value_t = 8, value_parser = clap::value_parser!(u32).range(1..))]
    keep: u32,
    /// The directory of the Go package [default: go/ of this repository]
    #[arg(long, value_name = "DIR")]
    out: Option<PathBuf>,
    #[command(flatten)]
    places: Places,
}

/// One kernel that the search may time.
struct Variant {
    kernel: Kernel,
    model: &'static Model,
    shape: Shape,
    /// The target, the setting and the model, as `neon_u2l_x925`. The text behind the target is a setting that a line
    /// of `kernels/rows/` takes.
    name: String,
    /// The name without the model.
    setting: String,
    /// Whether the kernel is of the coefficient-bit family, which reads no matrix.
    cbit: bool,
}

/// What the model says about the block loop of a variant.
struct Modeled {
    code: Code,
    insns: usize,
    /// The cycles per 64 bytes of each input.
    cycles: f64,
}

impl SearchGenCmd {
    pub(crate) fn run(&self, x: &Out) -> Result<(), String> {
        let go = package_dir(self.out.as_deref())?;
        let arch = match self.arch {
            ArchName::Amd64 => &AMD64,
            ArchName::Arm64 => &ARM64,
        };
        let mut shapes: Vec<Shape> = self.shapes.iter().map(|s| s.shape).collect();
        shapes.sort();
        if shapes.windows(2).any(|w| w[0] == w[1]) {
            return Err("--shapes names a shape twice".into());
        }
        let mut variants = Vec::new();
        for s in &self.shapes {
            variants.extend(variants_of(arch, s)?);
        }
        let lowering = Lowering::new(&self.places, "search")?;
        let mca_cpu = self.mca_cpu.as_deref();
        let modeled = par_map(&variants, |v| model(&lowering, v, mca_cpu));

        let head = ["shape", "variant", "model", "insns", "cycles", "verdict"];
        let mut rows = vec![head.map(String::from).to_vec()];
        let mut kept: Vec<(&Variant, &Code)> = Vec::new();
        for s in &self.shapes {
            for cbit in [false, true] {
                let of_family = |v: &Variant| v.shape == s.shape && v.cbit == cbit;
                let family = variants.iter().zip(&modeled).filter(|(v, _)| of_family(v));
                let family: Vec<_> = family.collect();
                let ranked = family.iter().map(|(v, m)| {
                    let cycles = m.as_ref().map_or(f64::INFINITY, |m| m.cycles);
                    (cycles, v.name.as_str(), v.setting.as_str())
                });
                // The benchmark decides between the models of a setting that the user named.
                let keep = match s.setting {
                    Some(_) => usize::MAX,
                    None => self.keep as usize,
                };
                let choice = choose(&ranked.collect::<Vec<_>>(), keep);
                for ((v, modeled), chosen) in family.into_iter().zip(choice) {
                    let mut row = vec![
                        v.shape.to_string(),
                        v.name.clone(),
                        v.model.mcpu.to_string(),
                    ];
                    match modeled {
                        Ok(m) => {
                            row.extend([m.insns.to_string(), format!("{:.2}", m.cycles)]);
                            row.push(if chosen {
                                x.green("kept")
                            } else {
                                x.yellow("slower")
                            });
                            if chosen {
                                kept.push((v, &m.code));
                            }
                        }
                        Err(e) => row.extend(["-".into(), "-".into(), x.yellow(e)]),
                    }
                    rows.push(row);
                }
            }
        }
        print_rows(x, &rows);
        if kept.is_empty() {
            return Err("no variant was lowered".into());
        }
        let build = format!("gf256search && {BUILD_LINE}");
        let kernels: Vec<(&Kernel, &Code)> =
            kept.iter().map(|(v, code)| (&v.kernel, *code)).collect();
        let [asm, decl] = pair(&kernels, "")?;
        let [s_file, go_file, test_file] = file_names(arch);
        let variants: Vec<&Variant> = kept.iter().map(|(v, _)| *v).collect();
        for (name, text) in [
            (s_file, asm),
            (go_file, decl),
            (test_file, test_file_text(&variants)),
        ] {
            let path = go.join(name);
            let text = self::head(GENERATOR, &build) + &text;
            fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        x.step(&format!(
            "wrote {} variants of {} into {}",
            kept.len(),
            arch.go,
            go.display()
        ));
        x.plain("time them with go test -tags gf256search -run - -bench BenchmarkGF256Search, then run xtask search pick");
        Ok(())
    }
}

/// The variants of a shape: every target, model and setting of the table kernels, and then the coefficient-bit
/// kernels. A committed kernel is left out, because the package holds it already and the benchmark times it as the
/// base of its shape.
fn variants_of(arch: &'static Arch, s: &SearchShape) -> Result<Vec<Variant>, String> {
    static COMMITTED: LazyLock<HashSet<String>> = LazyLock::new(|| {
        let tables = table_kernels().into_iter().map(|k| k.name);
        tables.chain(cbit_kernel_names()).collect()
    });
    let shape = s.shape;
    let targets = || KERNEL_TARGETS.iter().filter(|t| t.arch.go == arch.go);
    let mut all = Vec::new();
    let mut push = |mut kernel: Kernel, model: &'static Model, setting: String, cbit| {
        if !COMMITTED.contains(&kernel.name) {
            kernel.slice = false;
            all.push(Variant {
                kernel,
                model,
                shape,
                name: format!("{setting}_{}", model.short),
                setting,
                cbit,
            });
        }
    };
    for t in targets() {
        for model in arch.models {
            for kn in settings(t, shape, true) {
                if s.setting.is_none_or(|only| only == kn) {
                    let kernel = table_kernel(t, shape, kn, Some(model), Form::Overwrite);
                    push(kernel, model, format!("{}_{kn}", t.name), false);
                }
            }
        }
    }
    // A target that borrows the coefficient-bit kernels of another one has none to search.
    for t in targets().filter(|t| t.cbit_of.is_none()) {
        let beta = match t.affine() {
            true => cheapest_beta(shape).ok_or("no beta folds the shape")?,
            false => 2,
        };
        let folded = CbitShape::tagged(shape, beta);
        let net = greedy_net(&folded)?;
        for model in arch.models {
            for &vectors in t.vectors {
                if s.setting.is_none_or(|only| only.vectors == vectors) {
                    let form = Form::Overwrite;
                    let kernel = cbit_kernel(t, &folded, vectors, form, &net, Some(model));
                    push(
                        kernel,
                        model,
                        format!("{}_cbit{beta}_u{vectors}", t.name),
                        true,
                    );
                }
            }
        }
    }
    Ok(all)
}

/// Lowers a variant and models its block loop on `mca_cpu`.
fn model(lowering: &Lowering, v: &Variant, mca_cpu: Option<&str>) -> Result<Modeled, String> {
    let (k, t) = (&v.kernel, v.kernel.target);
    let code = lowering.lower(k)?;
    let insns = block_loop(&code.listing, "kernel")?;
    let text = insns.join("\n");
    // The next lower count of data vectors shows what the family reaches with its values in registers.
    if v.cbit && uses_stack(&text) {
        return Err("the block loop spills to the stack".into());
    }
    let first = KERNEL_TARGETS.iter().find(|of| of.arch.go == t.arch.go);
    let cpu = mca_cpu.or(first.map(|t| t.mcpu)).unwrap_or_default();
    let args = [
        &format!("-mtriple={}", t.arch.triple),
        &format!("-mcpu={cpu}"),
        &format!("-mattr={}", t.mc_attrs()),
        &format!("-iterations={ITERATIONS}"),
        "-",
    ];
    let syntax = if t.arm() {
        ""
    } else {
        ".intel_syntax noprefix\n"
    };
    let out = lowering
        .llvm
        .tool("llvm-mca", &args, (syntax.to_string() + &text).as_bytes())?;
    let out = String::from_utf8_lossy(&out);
    let total = out
        .lines()
        .find_map(|l| l.trim().strip_prefix("Total Cycles:"));
    let total: f64 = total
        .and_then(|n| n.trim().parse().ok())
        .ok_or("llvm-mca wrote no total")?;
    Ok(Modeled {
        cycles: total / ITERATIONS as f64 * 64.0 / f64::from(k.bytes),
        insns: insns.len(),
        code,
    })
}

/// Reports whether an instruction names the stack pointer or the frame pointer.
fn uses_stack(text: &str) -> bool {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|word| ["sp", "rsp", "rbp"].contains(&word))
}

/// Which variants of one family of a shape to write. A variant is its modeled cycles, its name and its setting. The
/// cycles are infinite where the lowering failed.
///
/// The fastest variant of every setting is kept, because the model knows one CPU and the machine that times the
/// variants may be another. Beside them the best `keep` within the margin are kept. The name decides a tie, so two
/// runs write the same files.
fn choose(variants: &[(f64, &str, &str)], keep: usize) -> Vec<bool> {
    let mut order: Vec<usize> = (0..variants.len())
        .filter(|i| variants[*i].0.is_finite())
        .collect();
    order.sort_by(|a, b| {
        let ((a, name, _), (b, other, _)) = (variants[*a], variants[*b]);
        a.total_cmp(&b).then(name.cmp(other))
    });
    let mut chosen = vec![false; variants.len()];
    let mut settings = HashSet::new();
    for (rank, &at) in order.iter().enumerate() {
        let (cycles, _, setting) = variants[at];
        let near = keep == usize::MAX || cycles <= variants[order[0]].0 * (1.0 + MARGIN);
        chosen[at] = settings.insert(setting) || (near && rank < keep);
    }
    chosen
}

/// The generated files of an architecture. The .gitignore of the package lists their prefix.
fn file_names(arch: &Arch) -> [String; 3] {
    [".s", ".go", "_test.go"].map(|end| format!("galois_gf256search_{}{end}", arch.go))
}

/// The benchmark of the generated test file. The sizes of the shapes come from the harness of the package.
const BLOCK_BENCHMARK: &str = r#"
// BenchmarkGF256SearchBlock times the base of every searched shape and every variant kept for it at the two sizes of
// gf256SearchBlockSizes: a call of 4096 bytes, and the shard that a block of 1 MiB of the shape gives. That shard is
// the size that a storage server codes at a time. A run is named
// BenchmarkGF256SearchBlock/<shape>/<variant>/<size>.
func BenchmarkGF256SearchBlock(b *testing.B) {
	for _, sh := range searchShapes {
		b.Run(sh.name, func(b *testing.B) {
			base := gf256SearchBaseOf(b, sh)
			block := gf256SearchBlock(b, sh, base)
			sizes := gf256SearchBlockSizes(sh)
			b.Run("base", func(b *testing.B) {
				gf256SearchBenchBase(b, sh, block, sizes, base)
			})
			for i := range sh.variants {
				v := sh.variants[i]
				b.Run(v.name, func(b *testing.B) {
					if v.ready != nil && !v.ready() {
						b.Skipf("%s is built with a CPU feature this machine does not report", v.name)
					}
					call := gf256SearchCallOf(sh, &v, base.rows)
					gf256SearchBenchCall(b, sh, block, sizes, call)
				})
			}
		})
	}
}
"#;

/// The text of the generated test file: the table that the harness of the package reads, and a benchmark.
fn test_file_text(kept: &[&Variant]) -> String {
    let mut s = String::from(
        "package reedsolomon\n\nimport \"testing\"\n\n\
         // searchShapes are the shapes the search kept variants for. The harness of the search times the variants\n\
         // beside the code that the dispatch of this machine runs for the shape, under the name base.\n\
         var searchShapes = []gf256SearchShape{\n",
    );
    for of_shape in kept.chunk_by(|a, b| a.shape == b.shape) {
        let shape = of_shape[0].shape;
        s += &format!(
            "\t{{\n\t\tname:    \"{shape}\",\n\t\tinputs:  {},\n\t\toutputs: {},\n\
             \t\tvariants: []gf256SearchVariant{{\n",
            shape.inputs, shape.outputs
        );
        for v in of_shape {
            s += &format!("\t\t\t{},\n", table_entry(v));
        }
        s += "\t\t},\n\t},\n";
    }
    s + "}\n" + BLOCK_BENCHMARK
}

/// The Go literal of a variant: its name, the bytes of a pass, the form of its matrix argument and its CPU gate.
fn table_entry(v: &Variant) -> String {
    let t = v.kernel.target;
    let argument = match (v.cbit, t.affine()) {
        (true, _) => "cbit: true".to_string(),
        (_, true) => "nibble: 0".to_string(),
        _ => format!("nibble: {}", t.table_bytes()),
    };
    let ready = match t.gate {
        "" => String::new(),
        gate => format!("ready: func() bool {{ return {gate} }}, "),
    };
    format!(
        "{{name: \"{}\", bytes: {}, {argument}, {ready}kernel: {}}}",
        v.name, v.kernel.bytes, v.kernel.name
    )
}

/// The part `clean`.
#[derive(clap::Args)]
pub(crate) struct SearchCleanCmd {
    /// The directory of the Go package [default: go/ of this repository]
    #[arg(long, value_name = "DIR")]
    out: Option<PathBuf>,
}

impl SearchCleanCmd {
    pub(crate) fn run(&self, x: &Out) -> Result<(), String> {
        let go = package_dir(self.out.as_deref())?;
        for name in [&AMD64, &ARM64].into_iter().flat_map(file_names) {
            match fs::remove_file(go.join(&name)) {
                Ok(()) => x.step(&format!("removed {name}")),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(format!("{name}: {e}")),
            }
        }
        Ok(())
    }
}

/// The part `pick`.
#[derive(clap::Args)]
pub(crate) struct SearchPickCmd {
    /// The output of BenchmarkGF256Search or BenchmarkGF256SearchBlock. A line `== core <n>` opens the runs of a core
    file: PathBuf,
}

/// The name that the benchmark gives the code that the dispatch runs today.
const BASE: &str = "base";

/// The runs of one shape on one core.
struct ShapeRuns {
    shape: Shape,
    /// The variant, the bytes per shard and the MB/s of every run, in the order of the file.
    runs: Vec<(String, u32, f64)>,
}

impl SearchPickCmd {
    pub(crate) fn run(&self, x: &Out) -> Result<(), String> {
        let named = |e: &dyn std::fmt::Display| format!("{}: {e}", self.file.display());
        let text = fs::read_to_string(&self.file).map_err(|e| named(&e))?;
        let sections = sections(&text);
        if sections.is_empty() {
            return Err(named(&"no benchmark of the search"));
        }
        for (core, shapes) in sections {
            if !core.is_empty() {
                x.plain(&x.green(&format!("\ncore {core}")));
            }
            for s in shapes {
                print_shape(x, &s);
                x.step(&s.winner().map_err(|e| named(&e))?);
            }
        }
        Ok(())
    }
}

/// The runs of every core of a benchmark output. Without a line that names a core, the core is the empty text. The
/// runs before the first such line are left out.
fn sections(text: &str) -> Vec<(String, Vec<ShapeRuns>)> {
    static CORE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?m)^== core ([0-9]+)\s*$").unwrap());
    let mut starts: Vec<(String, usize)> = CORE
        .captures_iter(text)
        .map(|c| (c[1].to_string(), c.get_match().end()))
        .collect();
    if starts.is_empty() {
        starts.push((String::new(), 0));
    }
    let mut all = Vec::new();
    for (at, (core, start)) in starts.iter().enumerate() {
        let end = starts.get(at + 1).map_or(text.len(), |(_, next)| *next);
        let mut shapes: Vec<ShapeRuns> = Vec::new();
        for (name, mbps) in parse_bench_output(&text[*start..end]) {
            let Some((shape, variant, size)) = parse_name(&name) else {
                continue;
            };
            let held = shapes.iter().position(|s| s.shape == shape);
            let held = held.unwrap_or_else(|| {
                let runs = Vec::new();
                shapes.push(ShapeRuns { shape, runs });
                shapes.len() - 1
            });
            shapes[held].runs.push((variant, size, mbps));
        }
        if !shapes.is_empty() {
            all.push((core.clone(), shapes));
        }
    }
    all
}

/// Reads the shape, the variant and the bytes per shard from `BenchmarkGF256Search/12x4/neon_u2l_x925/87360`.
fn parse_name(name: &str) -> Option<(Shape, String, u32)> {
    let parts: Vec<&str> = name.split('/').collect();
    match parts[..] {
        [
            "BenchmarkGF256Search" | "BenchmarkGF256SearchBlock",
            shape,
            variant,
            size,
        ] => Some((
            Shape::parse(shape)?,
            variant.to_string(),
            size.parse().ok()?,
        )),
        _ => None,
    }
}

impl ShapeRuns {
    /// The distinct values of the runs, in the order of the file.
    fn variants(&self) -> Vec<&str> {
        let mut seen = HashSet::new();
        let names = self.runs.iter().map(|(v, ..)| v.as_str());
        names.filter(|v| seen.insert(*v)).collect()
    }

    fn sizes(&self) -> Vec<u32> {
        let mut sizes: Vec<u32> = self.runs.iter().map(|r| r.1).collect();
        sizes.sort_unstable();
        sizes.dedup();
        sizes
    }

    fn stats(&self, variant: &str, size: u32) -> Option<Stats> {
        let of = self
            .runs
            .iter()
            .filter(|(v, s, _)| v == variant && *s == size);
        stats(&of.map(|r| r.2).collect::<Vec<_>>())
    }

    /// The variants of one family with their statistics, the fastest first. The name decides a tie. The base counts as
    /// a table variant.
    fn ranked(&self, size: u32, cbit: bool) -> Vec<(&str, Stats)> {
        let mut all: Vec<(&str, Stats)> = self
            .variants()
            .into_iter()
            .filter(|v| v.contains("_cbit") == cbit)
            .filter_map(|v| Some((v, self.stats(v, size)?)))
            .collect();
        all.sort_by(|(a, x), (b, y)| y.median.total_cmp(&x.median).then(a.cmp(b)));
        all
    }

    /// The line that names the winner at the largest size.
    ///
    /// A variant wins when its median beats every other one and its slowest run beats the median of the base.
    /// Otherwise the base stays. A coefficient-bit variant takes no part, because it codes one matrix only.
    fn winner(&self) -> Result<String, String> {
        let shape = self.shape;
        let size = *self.sizes().last().ok_or("a shape without a run")?;
        let base = self
            .stats(BASE, size)
            .ok_or_else(|| format!("{shape}: no run of {BASE} at {size} bytes"))?
            .median;
        let ranked = self.ranked(size, false);
        let (name, best) = ranked[0];
        let tied = ranked.get(1).is_some_and(|(_, s)| s.median == best.median);
        if tied || best.min <= base {
            return Ok(format!(
                "{shape}: {BASE} stays, because no variant beat its {base:.2} MB/s at {size} bytes"
            ));
        }
        Ok(format!(
            "{shape}: {name} wins with {:.2} MB/s at {size} bytes, against {base:.2} of {BASE}",
            best.median
        ))
    }
}

/// Prints every variant beside the base, and then the fastest variant of each family.
fn print_shape(x: &Out, s: &ShapeRuns) {
    let head = [
        "shape/size",
        "variant",
        "base MB/s",
        "base min",
        "base max",
        "MB/s",
        "min",
        "max",
    ];
    let mut rows = vec![head.map(String::from).to_vec()];
    let head = [
        "shape/size",
        "table variant",
        "MB/s",
        "cbit variant",
        "MB/s",
        "cbit/table",
    ];
    let mut best = vec![head.map(String::from).to_vec()];
    for size in s.sizes() {
        let place = format!("{}/{size}", s.shape);
        for v in s.variants() {
            let mut row = vec![place.clone(), v.to_string()];
            row.extend(cells(s.stats(BASE, size)));
            row.extend(cells(s.stats(v, size)));
            rows.push(row);
        }
        let mut row = vec![place];
        let families = [false, true].map(|cbit| s.ranked(size, cbit).first().copied());
        for family in families {
            row.push(family.map_or("-".into(), |(name, _)| name.to_string()));
            row.push(cells(family.map(|(_, s)| s))[0].clone());
        }
        row.push(match families {
            [Some((_, table)), Some((_, cbit))] => format!("{:.2}", cbit.median / table.median),
            _ => "-".into(),
        });
        best.push(row);
    }
    print_rows(x, &rows);
    print_rows(x, &best);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{GFNI512, NEON, shape};

    #[test]
    fn a_shape_of_the_list_may_name_one_setting() {
        let read = |text| SearchShape::parse(text).unwrap();
        assert_eq!(read("12x4").setting, None);
        assert_eq!(read("12x4/u1l").setting, Knob::parse("u1l"));
        assert_eq!(read("20x10").shape, shape(20, 10));
        for text in [
            "", "4", "4x4x4", "0x4", "4x0", "21x4", "4x11", "4x4/", "4x4/u1", "4x4/u1h/",
        ] {
            assert!(SearchShape::parse(text).is_err(), "{text:?}");
        }
    }

    /// The generated file joins the package, so a committed kernel in it would be declared twice.
    #[test]
    fn the_variants_are_every_setting_that_is_not_committed() {
        let all = |arch, text| variants_of(arch, &SearchShape::parse(text).unwrap()).unwrap();
        let names: Vec<String> = all(&ARM64, "4x4").into_iter().map(|v| v.name).collect();
        for name in [
            "neon_u1p_x925",
            "neonnosha3_u4l_n1",
            "sve256_u2h_nv2",
            "neon_cbit2_u4_a725",
        ] {
            assert!(names.contains(&name.to_string()), "{name}");
        }
        assert!(!names.iter().any(|n| n.starts_with("sve256_cbit")));
        let one = all(&AMD64, "8x1/u2l");
        assert!(one.iter().all(|v| v.cbit || v.setting.ends_with("_u2l")));
        // The row of this shape on avx512bw is ordered for the first model.
        assert!(!one.iter().any(|v| v.name == "avx512bw_u2l_spr"));
        assert!(one.iter().any(|v| v.name == "avx512bw_u2l_znver4"));
    }

    #[test]
    fn a_loop_that_names_the_stack_pointer_uses_the_stack() {
        for text in [
            "ldr q10, [sp, #16]",
            "vmovdqu64 zmm1, zmmword ptr [rsp + 64]",
        ] {
            assert!(uses_stack(text), "{text}");
        }
        assert!(!uses_stack("eor v8.16b, v9.16b, v10.16b\nb .LBBspill_1"));
    }

    #[test]
    fn the_fastest_variant_of_every_setting_is_kept() {
        let variants = [
            (12.0, "b_x", "b"),
            (10.0, "a_x", "a"),
            (10.5, "a_y", "a"),
            (10.4, "a_z", "a"),
            (30.0, "c_x", "c"),
            (30.0, "c_a", "c"),
            (f64::INFINITY, "d_x", "d"),
        ];
        let kept = |keep| {
            let chosen = choose(&variants, keep);
            let names = variants.iter().zip(chosen).filter(|(_, c)| *c);
            names.map(|(v, _)| v.1).collect::<Vec<_>>()
        };
        assert_eq!(kept(1), ["b_x", "a_x", "c_a"]);
        assert_eq!(kept(2), ["b_x", "a_x", "a_z", "c_a"]);
        assert_eq!(kept(8), ["b_x", "a_x", "a_y", "a_z", "c_a"]);
        assert_eq!(kept(usize::MAX).len(), 6);
    }

    #[test]
    fn the_table_of_the_harness_names_the_argument_and_the_gate_of_a_variant() {
        let variant = |t, model| Variant {
            kernel: table_kernel(
                t,
                shape(4, 4),
                Knob::parse("u1h").unwrap(),
                Some(model),
                Form::Overwrite,
            ),
            model,
            shape: shape(4, 4),
            name: "name".into(),
            setting: String::new(),
            cbit: false,
        };
        let gfni = variant(&GFNI512, &AMD64.models[0]);
        assert_eq!(
            table_entry(&gfni),
            "{name: \"name\", bytes: 64, nibble: 0, ready: func() bool { return cpuGfni512 }, \
             kernel: mulGFNI_4x4_64_mlir_u1h_spr}"
        );
        assert!(table_entry(&variant(&NEON, &ARM64.models[0])).contains("nibble: 32"));
        assert!(test_file_text(&[&gfni]).contains("\t\tname:    \"4x4\",\n"));
    }

    const OUTPUT: &str = "\
BenchmarkGF256Search/4x4/base/4096-8 1 1 ns/op 1.00 MB/s
== core 8
BenchmarkGF256Search/4x4/base/4096-8 1 1 ns/op 20.00 MB/s
BenchmarkGF256Search/4x4/base/87360-8 1 1 ns/op 18.00 MB/s
BenchmarkGF256Search/4x4/neon_u2h_x925/87360-8 1 1 ns/op 19.00 MB/s
BenchmarkGF256Search/4x4/neon_u2h_x925/87360-8 1 1 ns/op 19.50 MB/s
BenchmarkGF256SearchBlock/4x4/neon_cbit2_u1_x925/87360-8 1 1 ns/op 25.00 MB/s
== core 2
BenchmarkGF256Search/4x4/base/87360-2 1 1 ns/op 17.00 MB/s
BenchmarkGF256Search/4x4/neon_u2h_x925/87360-2 1 1 ns/op 16.00 MB/s
BenchmarkGF256Search/4x4/neon_u2h_x925/87360-2 1 1 ns/op 19.00 MB/s
";

    #[test]
    fn a_variant_wins_only_when_every_run_beats_the_base() {
        let cores = sections(OUTPUT);
        let winner = |at: usize| cores[at].1[0].winner().unwrap();
        assert_eq!((cores[0].0.as_str(), cores[1].0.as_str()), ("8", "2"));
        assert!(
            winner(0).starts_with("4x4: neon_u2h_x925 wins with 19.25"),
            "{}",
            winner(0)
        );
        assert!(winner(1).starts_with("4x4: base stays"), "{}", winner(1));
        assert_eq!(cores[0].1[0].ranked(87360, true)[0].0, "neon_cbit2_u1_x925");

        let tie = OUTPUT.replace(
            "neon_cbit2_u1_x925/87360-8 1 1 ns/op 25.00",
            "neon_u1h_x925/87360-8 1 1 ns/op 19.25",
        );
        assert!(
            sections(&tie)[0].1[0]
                .winner()
                .unwrap()
                .contains("base stays")
        );
        let no_base = OUTPUT.replace("/base/", "/other/");
        assert!(sections(&no_base)[0].1[0].winner().is_err());
    }

    #[test]
    fn an_output_without_a_core_is_one_section() {
        let plain: String = OUTPUT
            .lines()
            .filter(|l| !l.starts_with("=="))
            .map(|l| format!("{l}\n"))
            .collect();
        let cores = sections(&plain);
        assert_eq!((cores.len(), cores[0].0.as_str()), (1, ""));
        assert_eq!(cores[0].1[0].runs.len(), 9);
        assert!(sections("BenchmarkGF256Kernel/4x4/mlir/4096-8 1 1 ns/op 1.00 MB/s\n").is_empty());
    }
}
