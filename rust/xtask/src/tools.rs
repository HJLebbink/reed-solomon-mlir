//! The LLVM tools the lowering runs, and the pass list of each step.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock};

/// The LLVM and MLIR tools of one run. An absent directory takes them from `PATH`.
#[derive(Clone)]
pub(crate) struct Llvm {
    dir: Option<PathBuf>,
    /// The program name of each tool a run found, so that the thousands of calls of one run look
    /// at the disk once per tool. It stands behind a reference count because one run needs the same
    /// tools twice over, for the lowering of a kernel and for the model of its loop, and both of them
    /// should look at the disk once.
    paths: Arc<OnceLock<Mutex<HashMap<String, PathBuf>>>>,
}

impl Llvm {
    pub(crate) fn new(dir: Option<PathBuf>) -> Self {
        Self {
            dir,
            paths: Arc::new(OnceLock::new()),
        }
    }

    /// The program name of the tool `name` in the directory of `self`.
    fn path(&self, name: &str) -> PathBuf {
        let dir = match &self.dir {
            None => return PathBuf::from(name),
            Some(dir) => dir,
        };
        let cache = self.paths.get_or_init(|| Mutex::new(HashMap::new()));
        let mut cache = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(known) = cache.get(name) {
            return known.clone();
        }
        let plain = dir.join(name);
        let found = if plain.is_file() {
            plain.clone()
        } else {
            let exe = with_exe(&plain);
            if exe.is_file() {
                exe
            } else {
                plain
            }
        };
        cache.insert(name.to_string(), found.clone());
        found
    }

    /// Runs the LLVM tool `name` with `args`, feeds it `input` on its standard input and returns
    /// what it wrote to its standard output.
    pub(crate) fn tool(&self, name: &str, args: &[&str], input: &[u8]) -> Result<Vec<u8>, String> {
        let mut child = Command::new(self.path(name))
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("{name}: {e}"))?;
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| format!("{name}: no standard input"))?;
        let input = input.to_vec();
        let writer = std::thread::spawn(move || {
            let _ = stdin.write_all(&input);
        });
        let out = child
            .wait_with_output()
            .map_err(|e| format!("{name}: {e}"))?;
        let _ = writer.join();
        if !out.status.success() {
            let text = String::from_utf8_lossy(&out.stderr);
            return Err(format!(
                "{name} {}: {text}",
                args.join(" "),
                text = text.trim()
            ));
        }
        Ok(out.stdout)
    }
}

/// The name of `path` with the `.exe` suffix a Windows tool carries.
fn with_exe(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".exe");
    PathBuf::from(name)
}

/// The pass that takes one level of the constant loops of the body away, fully unrolling every
/// loop whose bounds are constants. It is a pass of a function, and a nested pass manager is the
/// way to name one, and it runs `UNROLL_ROUNDS` times: one round removes the innermost loops of a
/// nest, so the deeper the loops of a body nest, the more rounds it needs. The lower command fails
/// when a loop of the body is left afterwards.
const UNROLL: &str = "func.func(affine-loop-unroll{unroll-factor=-1})";
const UNROLL_ROUNDS: usize = 6;

/// The arguments `mlir-opt` takes to bring a kernel from the dialects it is written in to the LLVM
/// dialect.
pub(crate) fn passes() -> Vec<&'static str> {
    vec![pipeline()]
}

/// The pass list of the lowering. The constant loops of the body go first, so that the block loop
/// holds straight-line code the way the kernels written by hand do, and `lower-affine` then takes
/// the affine dialect to the standard ones; the rest is the list the kernels of this package have
/// always been lowered with.
static PIPELINE: OnceLock<String> = OnceLock::new();

/// The `--pass-pipeline=` argument of `mlir-opt`, built once per process.
pub(crate) fn pipeline() -> &'static str {
    PIPELINE.get_or_init(build_pipeline).as_str()
}

/// The pass list of the lowering as one `mlir-opt` pipeline string.
fn build_pipeline() -> String {
    let tail = [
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
    ];
    let mut steps: Vec<&str> = vec![UNROLL; UNROLL_ROUNDS];
    steps.extend_from_slice(&tail);
    format!("--pass-pipeline=builtin.module({})", steps.join(","))
}

/// Splits a comma separated list of a command line into its trimmed, non-empty items.
pub(crate) fn split_list(list: &str) -> Vec<String> {
    list.split(',')
        .map(|item| item.trim())
        .filter(|item| !item.is_empty())
        .map(String::from)
        .collect()
}

/// Splits `text` into its lines, whether they end in LF or in the CRLF of a Windows checkout or a
/// Windows tool. The empty element after a final newline stays.
pub(crate) fn split_lines(text: &str) -> Vec<&str> {
    let mut lines: Vec<&str> = Vec::new();
    for line in text.split_inclusive('\n') {
        let line = line.strip_suffix('\n').unwrap_or(line);
        lines.push(line.strip_suffix('\r').unwrap_or(line));
    }
    if text.is_empty() || text.ends_with('\n') {
        lines.push("");
    }
    lines
}
