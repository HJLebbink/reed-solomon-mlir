//! The command `lower`: the MLIR of `kernels/` becomes the generated files of the Go package and of the Rust crate.
//!
//! `mlir-opt`, `mlir-translate`, `opt` and `llc` turn a kernel into a listing, and `llvm-mc` turns the listing into
//! bytes. The checks of [`crate::asm`] keep out a kernel that could not run as a copy of its bytes. docs/lowering.md
//! describes the steps.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::asm::{Insn, assemble, check_reserved};
use crate::cbit::cbit_kernels;
use crate::cli::Out;
use crate::extract::extract;
use crate::kernels::{AMD64, ARM64, Kernel, table_kernels};
use crate::leo::leo_kernels;
use crate::tools::{Llvm, PIPELINE};
use crate::work::{RunDir, package_dir, repository};
use crate::xor::xor_kernels;
use crate::{goasm, rustasm};

/// The command that a generated file names in its first line.
pub(crate) const GENERATOR: &str = "xtask lower of github.com/HJLebbink/reed-solomon-mlir";

/// The flags of every command that runs the LLVM tools.
#[derive(clap::Args, Default)]
pub(crate) struct Places {
    /// The directory of the LLVM and MLIR tools [default: the tools on PATH]
    #[arg(long, value_name = "DIR")]
    pub llvm: Option<PathBuf>,
    /// The directory a run writes its files into and removes them from [default: rust/target/xtask]
    #[arg(long, value_name = "DIR")]
    pub work: Option<PathBuf>,
}

/// The command `lower`.
#[derive(clap::Args)]
pub(crate) struct LowerCmd {
    /// Compare the files instead of writing them, and fail when one differs
    #[arg(long)]
    pub check: bool,
    /// The directory of the Go package [default: go/ of this repository]
    #[arg(long, value_name = "DIR")]
    pub out: Option<PathBuf>,
    #[command(flatten)]
    pub places: Places,
}

impl LowerCmd {
    pub(crate) fn run(&self, x: &Out) -> Result<(), String> {
        let files = generated_files(package_dir(self.out.as_deref())?, &self.places)?;
        let mut wrong = 0;
        for (path, text) in &files {
            if !self.check {
                fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))?;
            } else if fs::read_to_string(path).ok().as_ref() != Some(text) {
                x.fail(&format!(
                    "{} is not what the lowering writes",
                    path.display()
                ));
                wrong += 1;
            }
        }
        if wrong > 0 {
            return Err(format!(
                "run xtask lower: {wrong} of {} files differ",
                files.len()
            ));
        }
        let did = if self.check {
            "match the lowering"
        } else {
            "written"
        };
        x.step(&format!("{} generated files {did}", files.len()));
        Ok(())
    }
}

/// Lowers every kernel and returns the path and the text of every generated file.
fn generated_files(go: PathBuf, places: &Places) -> Result<Vec<(PathBuf, String)>, String> {
    // One family per pair of Go files: the start of their names and the kernels.
    let families = [
        ("galois_gf256", table_kernels()),
        ("galois_gf256cbit", cbit_kernels()?),
        ("galois_leo", leo_kernels()),
        ("galois_xor", xor_kernels()),
    ];
    let kernels: Vec<&Kernel> = families.iter().flat_map(|(_, ks)| ks).collect();
    let lowering = Lowering::new(places, "lower")?;
    let codes: Vec<Code> = par_map(&kernels, |k| lowering.lower(k))
        .into_iter()
        .collect::<Result<_, _>>()?;
    let lowered: HashMap<&str, (&Kernel, &Code)> = kernels
        .iter()
        .zip(&codes)
        .map(|(k, code)| (k.name.as_str(), (*k, code)))
        .collect();

    let mut go_files = Vec::new();
    let mut rust_files = rustasm::table_files(&lowered)?;
    for (stem, kernels) in &families {
        let all: Vec<(&Kernel, &Code)> = kernels.iter().map(|k| lowered[k.name.as_str()]).collect();
        for arch in [&AMD64, &ARM64] {
            let of_arch = all.iter().filter(|(k, _)| k.target.arch.go == arch.go);
            let of_arch: Vec<_> = of_arch.copied().collect();
            let lead = match *stem {
                "galois_gf256cbit" => goasm::cbit_tables(arch),
                _ => String::new(),
            };
            go_files.extend(goasm::files(stem, arch, &of_arch, &lead)?);
        }
        match *stem {
            "galois_leo" => {
                rust_files.extend(rustasm::family_files("leo", "Leopard kernels", &all)?)
            }
            "galois_xor" => {
                rust_files.extend(rustasm::family_files("xor", "binary XOR kernels", &all)?)
            }
            _ => {}
        }
    }
    for arch in [&AMD64, &ARM64] {
        go_files.extend(goasm::dispatch_files(arch));
    }
    let rust = repository().join("rust/reedsolomon/src");
    let in_dir = |dir: PathBuf| move |(name, text): (String, String)| (dir.join(name), text);
    let files = go_files.into_iter().map(in_dir(go));
    Ok(files
        .chain(rust_files.into_iter().map(in_dir(rust)))
        .collect())
}

/// The machine code of a kernel.
#[derive(Default)]
pub(crate) struct Code {
    /// The code and, behind it, the constant pool that the code reads relative to the instruction pointer.
    pub bytes: Vec<u8>,
    /// The bytes of the code alone.
    pub len: usize,
    pub insns: Vec<Insn>,
    /// The deepest byte of stack that the kernel reaches below the pointer it is entered with.
    pub depth: i64,
    /// What `llc` wrote.
    pub listing: String,
}

/// The tools and the work directory of one run.
pub(crate) struct Lowering {
    pub llvm: Llvm,
    work: RunDir,
}

impl Lowering {
    pub(crate) fn new(places: &Places, tag: &str) -> Result<Self, String> {
        Ok(Self {
            llvm: Llvm::new(places.llvm.clone()),
            work: RunDir::new(places.work.as_deref(), tag)?,
        })
    }

    pub(crate) fn lower(&self, k: &Kernel) -> Result<Code, String> {
        self.steps(k).map_err(|e| format!("{}: {e}", k.name))
    }

    fn steps(&self, k: &Kernel) -> Result<Code, String> {
        let t = k.target;
        let mlir = mlir_of(k)?;
        let dialect = self
            .llvm
            .tool("mlir-opt", &[&PIPELINE, "-"], mlir.as_bytes())?;
        let ir = self
            .llvm
            .tool("mlir-translate", &["--mlir-to-llvmir", "-"], &dialect)?;

        let attrs = [t.attrs, t.arch.reserved].concat().join(",");
        let mut flags = vec![
            format!("-mtriple={}", t.arch.triple),
            format!("-mcpu={}", if t.arm() { "generic" } else { "x86-64" }),
            format!("-mtune={}", k.model.map_or(t.mcpu, |m| m.mcpu)),
            format!("-mattr={attrs}"),
        ];
        flags.extend(t.flags.iter().map(|f| f.to_string()));
        if !t.arm() {
            flags.push("-x86-asm-syntax=intel".into());
        }
        let run = |tool: &str, own: &[&str], input: &[u8]| {
            let shared = flags.iter().map(String::as_str);
            let args: Vec<&str> = own
                .iter()
                .copied()
                .chain(shared)
                .chain(["-", "-o", "-"])
                .collect();
            self.llvm.tool(tool, &args, input)
        };
        let ir = run(
            "opt",
            &[k.opt, &["-force-attribute=noredzone"]].concat(),
            &ir,
        )?;
        let usage = self.work.join(&k.name).with_extension("su");
        let report = format!("--stack-usage-file={}", usage.display());
        let mut own = vec!["-O3", "-asm-verbose=false", &report];
        if !k.plain {
            own.extend(t.llc);
        }
        let listing = run("llc", &own, &ir)?;

        let listing = String::from_utf8_lossy(&listing).into_owned();
        let body = extract(&listing, "kernel")?;
        let (bytes, len, insns) = assemble(&self.llvm, &body, &self.work.join(&k.name), t)?;
        check_reserved(t, &insns)?;
        let report = fs::read_to_string(&usage).map_err(|e| format!("{}: {e}", usage.display()))?;
        Ok(Code {
            bytes,
            len,
            insns,
            depth: stack_depth(&report, &listing)?,
            listing,
        })
    }
}

/// The deepest byte of stack that the function `kernel` reaches, from the report of `llc`. A line of the report reads
/// `<stdin>:kernel`, the bytes and `static`, with tabs between them. The forced attribute `noredzone` keeps the code
/// from writing below the bytes that it takes.
///
/// The report leaves out the part of a frame that holds SVE registers, so a kernel with such a part is an error.
fn stack_depth(report: &str, listing: &str) -> Result<i64, String> {
    if listing.contains("addvl\tsp") {
        return Err("the kernel keeps an SVE register on the stack".into());
    }
    let line = report.lines().find_map(|l| l.split_once(":kernel\t"));
    line.and_then(|(_, rest)| rest.strip_suffix("\tstatic")?.parse().ok())
        .ok_or_else(|| format!("llc reports no fixed stack of the kernel:\n{report}"))
}

/// The MLIR of a kernel: its aliases, its files and its own body.
fn mlir_of(k: &Kernel) -> Result<String, String> {
    let mut text = k.aliases.clone();
    for name in ["common.mlir"].iter().chain(&k.files) {
        let path = repository().join("kernels/mlir").join(name);
        text += &fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(text + &k.body)
}

/// Runs `work` on every item with one thread per CPU. The answers stand in the order of the items.
pub(crate) fn par_map<T: Sync, R: Send + Sync>(
    items: &[T],
    work: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let answers: Vec<OnceLock<R>> = items.iter().map(|_| OnceLock::new()).collect();
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, usize::from) {
            scope.spawn(|| {
                loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(at) else { break };
                    let _ = answers[at].set(work(item));
                }
            });
        }
    });
    let answers = answers.into_iter().map(OnceLock::into_inner);
    answers
        .map(|a| a.expect("a thread ran every item"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file under `kernels/mlir/` that no kernel reads would go stale unseen, and a wrong name would fail only a
    /// run with the LLVM tools.
    #[test]
    fn the_kernels_read_every_mlir_file() {
        let families = [
            table_kernels(),
            cbit_kernels().unwrap(),
            leo_kernels(),
            xor_kernels(),
        ];
        let mut used = vec!["common.mlir"];
        for k in families.iter().flatten() {
            used.extend(&k.files);
            mlir_of(k).unwrap();
        }
        for entry in fs::read_dir(repository().join("kernels/mlir")).unwrap() {
            let name = entry.unwrap().file_name().into_string().unwrap();
            assert!(used.contains(&name.as_str()), "no kernel reads {name}");
        }
    }

    #[test]
    fn the_report_of_llc_gives_the_stack_of_the_kernel() {
        let report = "<stdin>:at\t8\tstatic\n<stdin>:kernel\t168\tstatic\n";
        assert_eq!(stack_depth(report, ""), Ok(168));
        assert!(stack_depth("<stdin>:kernel\t168\tdynamic\n", "").is_err());
        assert!(stack_depth("", "").is_err());
        assert!(stack_depth(report, "\taddvl\tsp, sp, #-1\n").is_err());
    }

    #[test]
    fn the_answers_stand_in_the_order_of_the_items() {
        let items: Vec<usize> = (0..100).collect();
        assert_eq!(
            par_map(&items, |n| 2 * n),
            items.iter().map(|n| 2 * n).collect::<Vec<_>>()
        );
    }
}
