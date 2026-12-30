//! The programs that the commands run, and the passes of `mlir-opt`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::LazyLock;

/// The LLVM and MLIR tools of one run: those of a directory, or those on `PATH`.
#[derive(Clone)]
pub(crate) struct Llvm {
    dir: Option<PathBuf>,
}

impl Llvm {
    pub(crate) fn new(dir: Option<PathBuf>) -> Self {
        Self { dir }
    }

    /// Runs the tool `name` with `input` on its standard input and returns its standard output.
    pub(crate) fn tool(&self, name: &str, args: &[&str], input: &[u8]) -> Result<Vec<u8>, String> {
        let program = match &self.dir {
            Some(dir) => dir.join(name),
            None => PathBuf::from(name),
        };
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("{name}: {e}"))?;
        let mut stdin = child.stdin.take().expect("the standard input is a pipe");
        // A tool can fill the pipe of its output before it has read all of its input, so a thread of its own
        // writes the input.
        let out = std::thread::scope(|s| {
            s.spawn(move || stdin.write_all(input));
            child.wait_with_output()
        })
        .map_err(|e| format!("{name}: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "{name} {}: {}",
                args.join(" "),
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        Ok(out.stdout)
    }
}

/// The argument of `mlir-opt` that names the passes from the dialects of a kernel to the LLVM dialect.
///
/// The first passes unroll the constant loops, so that the block loop holds straight-line code. One pass removes
/// the innermost loops of a nest, so the count of passes bounds the depth of the nest. The lowering fails when a
/// loop is left.
pub(crate) static PIPELINE: LazyLock<String> = LazyLock::new(|| {
    let mut passes = vec!["func.func(affine-loop-unroll{unroll-factor=-1})"; 6];
    passes.extend([
        "lower-affine",
        "inline",
        "symbol-dce",
        "canonicalize",
        "convert-scf-to-cf",
        "func.func(lower-vector-multi-reduction)",
        "convert-vector-to-llvm",
        "convert-ub-to-llvm",
        "convert-arith-to-llvm",
        "convert-cf-to-llvm",
        "convert-func-to-llvm",
        "reconcile-unrealized-casts",
    ]);
    format!("--pass-pipeline=builtin.module({})", passes.join(","))
});

/// Runs a program in a directory. Its output goes to the terminal.
pub(crate) fn run(program: &str, args: &[&str], dir: &Path) -> Result<(), String> {
    let line = format!("{program} {}", args.join(" "));
    println!("$ ({}) {line}", dir.display());
    let status = Command::new(program).args(args).current_dir(dir).status();
    match status.map_err(|e| format!("{line}: {e}"))? {
        status if status.success() => Ok(()),
        status => Err(format!("{line}: {status}")),
    }
}

/// Runs a program in a directory and returns what it wrote to its standard output.
pub(crate) fn output(program: &str, args: &[&str], dir: &Path) -> Result<String, String> {
    output_of(Command::new(program).args(args), dir)
}

/// Runs a prepared command in a directory and returns what it wrote to its standard output.
pub(crate) fn output_of(command: &mut Command, dir: &Path) -> Result<String, String> {
    let out = command.current_dir(dir).stdin(Stdio::null()).output();
    let out = out.map_err(|e| format!("{command:?}: {e}"))?;
    let (text, errors) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    match out.status.success() {
        true => Ok(text.into_owned()),
        false => Err(format!("{command:?}: {}\n{text}{errors}", out.status)),
    }
}
