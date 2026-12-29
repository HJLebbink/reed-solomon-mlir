//! The bench command: this tree against a base tree. One test binary is built per tree and the two
//! are run alternately, so that the machine drifts the same way under both. The table shows the
//! median of the runs of every benchmark with its smallest and its largest run.
//!
//! `--base upstream` times the package of `--out` against upstream, the Go package
//! github.com/klauspost/reedsolomon, instead of against another tree. The command copies that package
//! at the commit it pins into the work directory. The benchmark files of `go/` call nothing but the
//! API that the two packages share, and the command adds those files to the copy. The command builds
//! the test binary of the copy. The copy goes away with the files of the run, and nothing is written
//! into the copy that `--package` names.

use regex::Regex;
use std::cmp::max;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use crate::cli::Out;
use crate::copy_package;
use crate::download_package;
use crate::lower::{default_root, is_package_root, tool_root};
use crate::tools::split_lines;
use crate::work::WorkDir;

/// The benchmark family the command times when `--filter` names none: `BenchmarkBlock` of the package
/// in go/. `BenchmarkBlock` codes a block of an object with the kernels that the dispatch of the
/// machine runs.
pub(crate) const DEFAULT_FILTER: &str = "BenchmarkBlock";

/// The default of `--count`, the runs of each tree.
pub(crate) const DEFAULT_COUNT: i64 = 5;

/// The default of `--cpu`, which leaves every run on whatever core the system gives it.
pub(crate) const DEFAULT_CPU: i32 = -1;

/// The name `--base` takes for upstream. The command copies that package at the commit it pins and
/// adds the benchmark file of `go/` to the copy. The command times the copy beside the package of
/// `--out`. The copy, the test binary of the copy and the label of the column of the copy in the table
/// carry the same name.
pub(crate) const UPSTREAM: &str = "upstream";

/// The label of the package of `--out` when the other tree is upstream: the `go` directory of this
/// repository.
const CURRENT_LABEL: &str = "go/";

/// The benchmark files of `go/` that join the copy of upstream, so that the two trees run the same
/// benchmarks under the same names. The files hold the block benchmarks of `block_test.go`, the public
/// call benchmarks of `api_bench_test.go`, and the instruction set benchmarks of `isa_bench_test.go`.
const BENCHMARK_FILES: [&str; 3] = ["block_test.go", "api_bench_test.go", "isa_bench_test.go"];

/// The argument of `-test.run` that matches no test of the package. It holds no character the Windows
/// command line would take for its own.
const NO_TEST: &str = "xtask_no_test";

/// The test of the package that writes the listing of the method every row of the grid runs, and the
/// flag that asks that listing for its lines. The test lives in `go/grid_methods_test.go`, which is no
/// benchmark file. The tool never copies that file into the copy of upstream, so the test reads the
/// dispatch of its own package instead of stating a rule beside the copy.
const METHOD_TEST: &str = "TestGF256GridMethods";
const METHOD_FLAG: &str = "-grid-methods";

/// The head of a line of that listing, and the head of the line that names one dispatch table the CPU
/// of the run serves.
const METHOD_PREFIX: &str = "xtask-method\t";
const TABLE_PREFIX: &str = "xtask-table\t";

/// The flag that walks the grid, and the flag that leaves the kernels with the ternary XOR of the SHA3
/// extension out of both trees.
const GRID_FLAG: &str = "-grid";
const NO_SHA3_FLAG: &str = "-no-sha3";

/// The cell of a column that has nothing to say about a row.
const NO_CELL: &str = "-";

/// The bench command, run as `cargo xtask bench --base <tree> --out <package>`, or with
/// `--base upstream` beside a copy of upstream.
pub(crate) struct BenchCmd {
    /// The tree to time against, or `UPSTREAM` for the upstream package at the pinned commit.
    pub base: String,
    /// The package to time beside it, which `--out` names or `default_root` fills in.
    pub out: String,
    /// A local copy of the upstream package at the pinned commit, which `--package` names for a
    /// machine without network. Left alone, the go command provides that copy.
    pub package: String,
    /// The benchmarks to run, passed to `-test.bench`.
    pub filter: String,
    /// The runs of each tree.
    pub count: i64,
    /// The core every run is pinned to, or `DEFAULT_CPU` for none.
    pub cpu: i32,
    /// The build tags of both trees, as `go test -tags` takes them.
    pub tags: String,
    /// The work directory the two test binaries and the output of every run are written into, as
    /// `--work` names it.
    pub work: String,
    /// The grid mode of `--grid`: both test binaries are run with `-grid`. The flag makes
    /// `BenchmarkBlock`, `BenchmarkReconstruct` and `BenchmarkISA` walk the 64 shapes a MinIO erasure
    /// set gives at one goroutine. Without the flag the three walk the two shapes of a storage server.
    pub grid: bool,
    /// `--no-sha3`: both test binaries are run with `-no-sha3`, which puts every codec of both trees
    /// on the kernels of the cores that have no ternary XOR of the SHA3 extension.
    pub no_sha3: bool,
    /// The Markdown file `--report` writes, which holds the table of the run beside the method each of
    /// the two trees ran. Empty writes no file.
    pub report: String,
    /// The architecture `--print-rule` names, whose rule of upstream is printed for every shape of the
    /// grid, after which the run ends. Empty prints nothing.
    pub print_rule: String,
}

/// One of the trees the bench command times: where it is, the test binary built from it, and the
/// MB/s every run of every benchmark of it reported.
struct Tree {
    /// The name of the tree in the report and in the head of the table.
    label: &'static str,
    /// The stem of the files the run writes for this tree: `label` without the characters that the
    /// file names of the running system cannot hold.
    tag: String,
    dir: String,
    bin: PathBuf,
    values: BTreeMap<String, Vec<f64>>,
    /// The line that named the instruction sets the binary of this tree runs. The `TestMain` of
    /// upstream prints that line ahead of its first benchmark, and no run of this repository prints
    /// such a line. The rule of upstream reads the machine out of the line.
    using: Option<String>,
}

impl Tree {
    /// A tree that has no test binary and no run yet. The label of the upstream mode names the `go`
    /// directory of this repository, and the slash of that name is a directory separator in a path.
    fn new(label: &'static str, dir: String) -> Self {
        Self {
            label,
            tag: label.replace(['/', '\\'], ""),
            dir,
            bin: PathBuf::new(),
            values: BTreeMap::new(),
            using: None,
        }
    }
}

/// A run of a test binary that failed. The struct holds the line the tool prints in red, the text
/// that ends the run, and the output of the binary to echo beside those two.
struct Failure {
    line: String,
    message: String,
    output: String,
}

impl BenchCmd {
    /// Builds one test binary per tree, runs the two alternately `count` times each, and prints the
    /// table of their medians. The trees are the package of `--out` and the tree of `--base`, or, when
    /// `--base` names upstream, that package and a copy of upstream.
    pub(crate) fn run(&mut self, x: &Out) -> Result<(), String> {
        if !self.print_rule.is_empty() {
            return print_rule(&self.print_rule, x);
        }
        let upstream = is_upstream(&self.base);
        if !self.report.is_empty() && !upstream {
            return Err(String::from(
                "--report needs --base upstream: the report names the method that the rule of \
                 upstream answers, which no tree of a repository has",
            ));
        }
        if upstream {
            if !self.package.is_empty() && !is_package_root(&self.package) {
                return Err(format!(
                    "{} is no reedsolomon package: --package wants a copy of the upstream package \
                     at the commit the tool pins",
                    self.package
                ));
            }
        } else if !is_package_root(&self.base) {
            return Err(format!(
                "{} is no reedsolomon package: the trees of bench hold its go.mod",
                self.base
            ));
        }
        // Left alone, --out is the go directory of this repository, the directory that lower and
        // search gen fill in too.
        default_root(&mut self.out)?;
        check_filter(self.cpu, &self.filter)?;

        let work = WorkDir::of(&self.work)?;
        let tmp = work.dir("bench");
        let mut trees = Vec::new();
        if upstream {
            let dir = self.copy_upstream(x, &tmp)?;
            trees.push(Tree::new(UPSTREAM, dir.to_string_lossy().into_owned()));
        } else {
            trees.push(Tree::new("base", self.base.clone()));
        }
        trees.push(Tree::new(
            if upstream { CURRENT_LABEL } else { "this" },
            self.out.clone(),
        ));
        for t in &mut trees {
            self.build(x, t, &tmp)?;
        }
        // The listing of the method every row runs is read once, before anything is timed. A tree whose
        // package lost the test of the listing ends the run instead of a table of dashes.
        let listing = if self.report.is_empty() {
            Listing::default()
        } else {
            self.read_listing(&trees[1])?
        };
        x.plain("");
        x.plain(&format!(
            "{} {} of each tree, {}, filter \"{}\"",
            self.count,
            plural(self.count, "run"),
            pin(self.cpu),
            self.filter
        ));
        for t in &trees {
            x.plain(&format!("  {}: {}", t.label, t.dir));
        }
        x.plain("");

        for run in 1..=self.count {
            for t in &mut trees {
                let n = self.time_run(t, &tmp, run).map_err(|f| {
                    x.fail(&f.line);
                    x.echo(f.output.as_bytes());
                    f.message
                })?;
                x.step(&format!(
                    "run {run} of {}: {}: {n} benchmarks",
                    self.count, t.label
                ));
            }
        }
        let names = table_names(&trees);
        if names.is_empty() {
            return Err(format!(
                "no benchmark of {} matched \"{}\", so nothing was timed",
                self.out, self.filter
            ));
        }
        print_table(x, &names, &trees);
        if !self.report.is_empty() {
            self.write_report(x, &names, &trees[0], &trees[1], &listing)?;
        }
        Ok(())
    }

    /// The copy of the upstream package that the command times beside `--out`: the copy `--package`
    /// names, or the commit the tool pins as the go command downloaded it. The benchmark files of
    /// `go/` join the copy, which is what gives the two trees the same benchmarks under the
    /// same names. Nothing is written into the directory `--package` names, and the copy goes
    /// away with the files of the run.
    fn copy_upstream(&self, x: &Out, tmp: &Path) -> Result<PathBuf, String> {
        let source = if self.package.is_empty() {
            download_package(tmp)?
        } else {
            PathBuf::from(&self.package)
        };
        let copy = tmp.join(UPSTREAM);
        copy_package(&source, &copy)?;
        let mut added = Vec::with_capacity(BENCHMARK_FILES.len());
        for name in BENCHMARK_FILES {
            let file = benchmark_file(name)?;
            fs::copy(&file, copy.join(name))
                .map_err(|e| format!("{} into {}: {e}", file.display(), copy.display()))?;
            added.push(file.display().to_string());
        }
        x.step(&format!(
            "copy of {} in {}, with {}",
            source.display(),
            copy.display(),
            added.join(", ")
        ));
        Ok(copy)
    }

    /// Writes the test binary of `t` into `tmp`.
    fn build(&self, x: &Out, t: &mut Tree, tmp: &Path) -> Result<(), String> {
        t.bin = tmp.join(exe_name(&format!("{}.test", t.tag)));
        let out = Command::new("go")
            .args(["test", "-c", "-o"])
            .arg(&t.bin)
            .args(self.tag_args())
            .arg(".")
            .current_dir(&t.dir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .map_err(|e| format!("go test -c in {}: {e}", t.dir))?;
        if !out.status.success() {
            x.echo(&out.stdout);
            x.echo(&out.stderr);
            return Err(format!(
                "go test -c in {}: exit status {}",
                t.dir,
                out.status.code().unwrap_or(1)
            ));
        }
        x.step(&format!("built the test binary of {}", t.dir));
        Ok(())
    }

    /// Runs one benchmark run of `t` and returns the number of benchmarks it read. That run writes its
    /// output to a file, because a pinned run reaches the tool through a shell.
    fn time_run(&self, t: &mut Tree, tmp: &Path, run: i64) -> Result<usize, Failure> {
        let path = tmp.join(format!("{}-{run}.out", t.tag));
        let file = fs::File::create(&path).map_err(|e| self.failure(t, &e.to_string(), ""))?;
        let stderr = file
            .try_clone()
            .map_err(|e| self.failure(t, &e.to_string(), ""))?;
        let (name, argv) = pin_args(self.cpu, &t.bin, &self.run_args());
        let status = Command::new(name)
            .args(&argv)
            .current_dir(&t.dir)
            .stdout(Stdio::from(file))
            .stderr(Stdio::from(stderr))
            .status()
            .map_err(|e| self.failure(t, &e.to_string(), ""))?;
        let text = fs::read_to_string(&path).map_err(|e| self.failure(t, &e.to_string(), ""))?;
        if t.using.is_none() {
            t.using = using_line(&text);
        }
        if !status.success() {
            return Err(self.failure(
                t,
                &format!("exit status {}", status.code().unwrap_or(1)),
                &text,
            ));
        }
        let runs = parse_bench_output(&text);
        if runs.is_empty() {
            return Err(self.failure(t, "no benchmark ran", &text));
        }
        let count = runs.len();
        for r in runs {
            t.values.entry(r.name).or_default().push(r.mbps);
        }
        Ok(count)
    }

    /// The arguments that give `--tags`, when the run asks for any.
    fn tag_args(&self) -> Vec<&str> {
        if self.tags.is_empty() {
            vec![]
        } else {
            vec!["-tags", self.tags.as_str()]
        }
    }

    /// The arguments of one run of a test binary: the benchmarks of the filter with the flags of the
    /// grid mode. Both trees get the same arguments, so the two walk the same rows under the same names.
    fn run_args(&self) -> Vec<String> {
        let mut args = bench_args(&self.filter);
        args.extend(self.flag_args().iter().map(|flag| (*flag).to_string()));
        args
    }

    /// The flags of the grid mode: `-grid` and `-no-sha3`. The `-grid` flag walks the 64 shapes of a
    /// MinIO erasure set at one goroutine. The `-no-sha3` flag leaves the kernels with the ternary XOR
    /// of the SHA3 extension out of every codec of the binary. Both packages know both flags. The tool
    /// copies the benchmark file that defines `-grid` into the copy of upstream itself. The `-no-sha3`
    /// flag is the flag of the test file of upstream, which `go/grid_methods_test.go` of this
    /// repository carries under the same name for its own dispatch tables.
    fn flag_args(&self) -> Vec<&'static str> {
        let mut flags = Vec::new();
        if self.grid {
            flags.push(GRID_FLAG);
        }
        if self.no_sha3 {
            flags.push(NO_SHA3_FLAG);
        }
        flags
    }

    /// The listing of the method every row runs, which the test of the listing of the tree of `--out`
    /// writes. No benchmark of either tree runs here, and nothing is timed.
    fn read_listing(&self, t: &Tree) -> Result<Listing, String> {
        let mut argv = vec![format!("-test.run={METHOD_TEST}"), METHOD_FLAG.to_string()];
        argv.extend(self.flag_args().iter().map(|flag| (*flag).to_string()));
        let out = Command::new(&t.bin)
            .args(&argv)
            .current_dir(&t.dir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .map_err(|e| format!("{} {}: {e}", t.bin.display(), argv.join(" ")))?;
        let cmd = format!("{} {}", t.bin.display(), argv.join(" "));
        if !out.status.success() {
            return Err(format!(
                "{cmd}: exit status {}, which needs the test {METHOD_TEST} of the package of {}",
                out.status.code().unwrap_or(1),
                t.dir
            ));
        }
        let listing = parse_listing(&String::from_utf8_lossy(&out.stdout));
        if listing.methods.is_empty() {
            return Err(format!(
                "{cmd}: wrote no method line, so a report of that run could name no method"
            ));
        }
        Ok(listing)
    }

    /// The Markdown file of `--report`: the rows of the table of the run with the method each of the
    /// two trees ran beside them. A difference in MB/s can then be read as a difference of kernels
    /// rather than left as a number.
    fn write_report(
        &self,
        x: &Out,
        names: &[String],
        base: &Tree,
        current: &Tree,
        listing: &Listing,
    ) -> Result<(), String> {
        let arch = Arch::host().ok_or_else(|| {
            String::from(
                "--report needs a machine of amd64 or arm64, the two architectures the dispatch of \
                 this package serves",
            )
        })?;
        let isa = Isa::of_machine(arch, base.using.as_deref(), &listing.tables, self.no_sha3)
            .ok_or_else(|| {
                format!(
                "the run of {} wrote no line naming the instruction sets it runs and no dispatch \
                 table of this machine, so the rule of upstream has nothing to answer on",
                base.dir
            )
            })?;
        let rows = report_rows(names, base, current, listing, arch, isa)?;
        let head = report_head(base, current);
        let mut doc = report_intro(self, arch, &isa, base, current, listing);
        doc.push_str(&markdown_table(&head, &rows));
        fs::write(&self.report, &doc)
            .map_err(|e| format!("write {}: {e}", Path::new(&self.report).display()))?;
        x.plain(&format!(
            "wrote the report of the run to {}",
            Path::new(&self.report).display()
        ));
        Ok(())
    }

    /// The failure of one run of `t`: the command line of that run names it.
    fn failure(&self, t: &Tree, message: &str, output: &str) -> Failure {
        Failure {
            line: format!(
                "{} {}: {message}",
                t.bin.display(),
                self.run_args().join(" ")
            ),
            message: message.to_string(),
            output: output.to_string(),
        }
    }
}

/// How the runs of the table were pinned, which is what a difference under three percent needs before
/// it means anything.
fn pin(cpu: i32) -> String {
    if cpu < 0 {
        return String::from("no pinning");
    }
    if cfg!(windows) {
        format!("pinned to core {cpu} with start /affinity")
    } else if cfg!(target_os = "linux") {
        format!("pinned to core {cpu} with taskset")
    } else {
        format!("wanting core {cpu}, which this system cannot pin")
    }
}

/// The arguments of one run of a test binary: no test, the benchmarks of `filter`, and one iteration
/// each.
fn bench_args(filter: &str) -> Vec<String> {
    vec![
        format!("-test.run={NO_TEST}"),
        format!("-test.bench={filter}"),
        "-test.count=1".to_string(),
    ]
}

/// The program and its arguments that run `bin` with `args` on core `cpu`, or on any core when `cpu`
/// is negative. Windows starts the binary through cmd, because that is what can give it an affinity
/// mask; Linux has taskset.
fn pin_args(cpu: i32, bin: &Path, args: &[String]) -> (PathBuf, Vec<String>) {
    if cpu < 0 {
        return (bin.to_path_buf(), args.to_vec());
    }
    if cfg!(windows) {
        let mask = u64::checked_shl(1, u32::try_from(cpu).unwrap_or(u32::MAX)).unwrap_or(0);
        let mask = format!("{mask:x}");
        // The empty title keeps start from taking the path of the binary for one.
        let mut argv = vec![
            "/c".to_string(),
            "start".to_string(),
            "/b".to_string(),
            "/wait".to_string(),
            "/affinity".to_string(),
            mask,
            String::new(),
            bin.to_string_lossy().into_owned(),
        ];
        argv.extend(args.iter().cloned());
        return (PathBuf::from("cmd"), argv);
    }
    if cfg!(target_os = "linux") {
        let mut argv = vec!["-c".to_string(), cpu.to_string()];
        argv.push(bin.to_string_lossy().into_owned());
        argv.extend(args.iter().cloned());
        return (PathBuf::from("taskset"), argv);
    }
    (bin.to_path_buf(), args.to_vec())
}

/// Fails when the run would reach a shell and the filter holds a character that shell takes for its
/// own. The pinning of a Windows run goes through cmd, and cmd reads those characters as its own
/// syntax.
fn check_filter(cpu: i32, filter: &str) -> Result<(), String> {
    if !cfg!(windows) || cpu < 0 {
        return Ok(());
    }
    match filter.find(['&', '|', '<', '>', '^', '(']) {
        Some(i) => Err(format!(
            "the filter \"{filter}\" holds \"{}\", which the Windows command line takes for its own: run it without --cpu, or keep the filter to letters, digits, /, . and _",
            &filter[i..i + 1]
        )),
        None => Ok(()),
    }
}

/// The name of an executable of the running system.
fn exe_name(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    }
}

/// `word` with an s when `n` is more than one.
pub(crate) fn plural(n: i64, word: &str) -> String {
    if n == 1 {
        word.to_string()
    } else {
        format!("{word}s")
    }
}

/// One run of one benchmark: the name it printed under and the MB/s it reported.
#[derive(Debug)]
pub(crate) struct BenchRun {
    pub name: String,
    pub mbps: f64,
}

/// The MB/s of every benchmark line of `out`, the output one run of a test binary of
/// `go test -bench` wrote. The name of a line is padded to the width of the widest name of the run. The
/// words of a line are its fields whatever the padding between them. The name loses the parallelism go
/// test puts behind it. A benchmark that reports no MB/s is left out, because the table times MB/s. The
/// shape of a line of that output:
///
/// ```text
/// BenchmarkGF256Kernel/4x4/mlir/4096-8    573148    1802 ns/op    8934.55 MB/s    0 B/op    0 allocs/op
/// ```
pub(crate) fn parse_bench_output(out: &str) -> Vec<BenchRun> {
    let mut runs = Vec::new();
    for line in split_lines(out) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        match fields.first() {
            Some(name) if name.starts_with("Benchmark") => {}
            _ => continue,
        }
        if let Some(v) = metric(&fields, "MB/s") {
            runs.push(BenchRun {
                name: bench_name(fields[0]),
                mbps: v,
            });
        }
    }
    runs
}

/// The name of a benchmark line without the parallelism behind it.
fn bench_name(name: &str) -> String {
    re_bench_parallel().replace(name, "").into_owned()
}

/// The parallelism go test puts behind the name of a benchmark, the `-8` of
/// `BenchmarkGF256Kernel/4x4/mlir/4096-8`.
fn re_bench_parallel() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"-\d+$").expect("parallelism"))
}

/// The number that stands before the unit in the fields of a benchmark line.
fn metric(fields: &[&str], unit: &str) -> Option<f64> {
    for (i, word) in fields.iter().enumerate() {
        if *word != unit || i == 0 {
            continue;
        }
        return fields[i - 1].parse::<f64>().ok();
    }
    None
}

/// The median of the runs of one benchmark with the smallest and the largest of them.
#[derive(Clone, Copy)]
pub(crate) struct BenchStat {
    pub median: f64,
    pub min: f64,
    pub max: f64,
    pub runs: usize,
}

/// The median, the smallest and the largest of `values`. The median of an even number of runs is the
/// mean of the two that sit in the middle.
pub(crate) fn bench_stats(values: &[f64]) -> BenchStat {
    if values.is_empty() {
        return BenchStat {
            median: 0.0,
            min: 0.0,
            max: 0.0,
            runs: 0,
        };
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    let median = if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    };
    BenchStat {
        median,
        min: sorted[0],
        max: sorted[sorted.len() - 1],
        runs: values.len(),
    }
}

/// The names of the benchmarks both trees ran, in order.
fn table_names(trees: &[Tree]) -> Vec<String> {
    let mut names: Vec<&String> = trees.iter().flat_map(|t| t.values.keys()).collect();
    names.sort();
    names.dedup();
    names.into_iter().cloned().collect()
}

/// Writes one line per benchmark of `trees`, aligned on the columns of the head of the table.
fn print_table(x: &Out, names: &[String], trees: &[Tree]) {
    let (base, current) = (&trees[0], &trees[1]);
    let head = table_head(trees);
    let rows: Vec<Vec<String>> = names
        .iter()
        .map(|name| {
            let empty: Vec<f64> = Vec::new();
            let b = base.values.get(name).unwrap_or(&empty);
            let t = current.values.get(name).unwrap_or(&empty);
            let mut cells = vec![name.clone()];
            cells.extend(stat_cells(bench_stats(b)));
            cells.extend(stat_cells(bench_stats(t)));
            cells
        })
        .collect();
    print_rows(x, &head, &rows);
}

/// The columns of the table: the median MB/s of each tree beside the smallest and the largest
/// run of it, under the name of that tree. There is no ratio column: the medians are what to read.
fn table_head(trees: &[Tree]) -> Vec<String> {
    let mut head = vec![String::from("benchmark")];
    for t in trees {
        head.push(format!("{} MB/s", t.label));
        head.push(format!("{} min", t.label));
        head.push(format!("{} max", t.label));
    }
    head
}

/// Reports whether `--base` names upstream rather than a tree of a repository, which is the mode that
/// copies upstream at the commit the tool pins.
fn is_upstream(base: &str) -> bool {
    base.eq_ignore_ascii_case(UPSTREAM)
}

/// The file of `go/` that holds one family of benchmarks the copy of upstream gets too, named by one
/// entry of [`BENCHMARK_FILES`]. `block_test.go` holds `BenchmarkBlock` and `BenchmarkReconstruct`,
/// `api_bench_test.go` holds `BenchmarkAPI`, and `isa_bench_test.go` holds `BenchmarkISA`.
fn benchmark_file(name: &str) -> Result<PathBuf, String> {
    let root = tool_root()?;
    let file = root.join("go").join(name);
    if !file.is_file() {
        return Err(format!(
            "{} holds no {name}: the upstream base needs the benchmark files of go/",
            file.display()
        ));
    }
    Ok(file)
}

/// The median, the smallest and the largest MB/s of `s` as cells of a table.
pub(crate) fn stat_cells(s: BenchStat) -> Vec<String> {
    vec![
        mbps(s.median, s.runs),
        mbps(s.min, s.runs),
        mbps(s.max, s.runs),
    ]
}

/// Writes the head of a table and then its rows, each cell filled to the width of its column.
pub(crate) fn print_rows(x: &Out, head: &[String], rows: &[Vec<String>]) {
    let widths = column_widths(head, rows);
    x.plain(&row_line(head, &widths));
    for r in rows {
        x.plain(&row_line(r, &widths));
    }
}

/// The width of each column of a table: the widest cell of it, the head included.
fn column_widths(head: &[String], rows: &[Vec<String>]) -> Vec<usize> {
    let mut widths: Vec<usize> = head.iter().map(|h| h.chars().count()).collect();
    for r in rows {
        for (i, cell) in r.iter().enumerate() {
            widths[i] = max(widths[i], cell.chars().count());
        }
    }
    widths
}

/// The cells of a line of the table, each filled to the width of its column.
fn row_line(cells: &[String], widths: &[usize]) -> String {
    let mut line = String::new();
    for (i, cell) in cells.iter().enumerate() {
        if i > 0 {
            line.push_str("  ");
        }
        line.push_str(&pad(cell, widths[i]));
    }
    line.trim_end_matches(' ').to_string()
}

/// `s` filled with spaces on the right to `width`.
fn pad(s: &str, width: usize) -> String {
    let fill = width.saturating_sub(s.chars().count());
    format!("{s}{}", " ".repeat(fill))
}

/// One column of the table. The dash is for a benchmark that reported no MB/s, which the table cannot
/// time.
fn mbps(v: f64, runs: usize) -> String {
    if runs == 0 {
        return String::from("-");
    }
    format!("{v:.2}")
}

/// The listing that the test of the listing of the package of `--out` wrote for the run. The struct
/// holds the method of every row of the grid and the dispatch tables that the CPU of the run served.
#[derive(Clone, Default)]
pub(crate) struct Listing {
    /// The method of a row, by the name that row runs under.
    pub methods: BTreeMap<String, String>,
    /// The tables that the CPU served, by the name the dispatch file of the architecture gives them.
    pub tables: Vec<String>,
}

/// The lines of the listing of [`Listing`], read out of the output of the test binary. A method line
/// names a row and the method the dispatch runs for that row. A table line names one table the CPU
/// serves.
pub(crate) fn parse_listing(out: &str) -> Listing {
    let mut listing = Listing::default();
    for line in split_lines(out) {
        let line = line.trim_end_matches('\r');
        if let Some(rest) = line.strip_prefix(METHOD_PREFIX) {
            let mut fields = rest.split('\t');
            let (name, method) = (fields.next(), fields.next());
            match (name, method) {
                (Some(name), Some(method)) if !name.is_empty() && !method.is_empty() => {
                    listing.methods.insert(name.to_string(), method.to_string());
                }
                _ => {}
            }
        } else if let Some(name) = line.strip_prefix(TABLE_PREFIX) {
            if !name.is_empty() {
                listing.tables.push(name.to_string());
            }
        }
    }
    listing
}

/// The line that names the instruction sets a binary of upstream runs, which the `TestMain` of that
/// package prints before its first benchmark: `Using AVX2,AVX512+GFNI`.
fn using_line(out: &str) -> Option<String> {
    for line in split_lines(out) {
        if let Some(rest) = line.trim_end_matches('\r').strip_prefix("Using ") {
            if !rest.trim().is_empty() {
                return Some(rest.trim().to_string());
            }
        }
    }
    None
}

/// The architecture the rule of upstream is read on. The two architectures that the dispatch of this
/// package serves pick their kernels apart, so the rule needs one of them and never both.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Arch {
    /// x86-64, where upstream picks between the affine transform of GFNI on the 512-bit registers, the
    /// same transform on the 256-bit ones, and the nibble shuffles of AVX2.
    Amd64,
    /// arm64, where upstream picks between the scalable vector extension and the nibble shuffles of
    /// Advanced SIMD. The nibble shuffles of upstream stand in two kinds: the kernels with the ternary
    /// XOR of SHA3 and the kernels without that XOR.
    Arm64,
}

impl Arch {
    /// The architecture of the machine the tool sits on, which is the machine a table of the bench
    /// command timed. `cfg!` decides and nothing else: a comparison times the machine it runs on, and
    /// nothing that machine has in its environment says what its cores can do.
    pub(crate) fn host() -> Option<Self> {
        if cfg!(target_arch = "x86_64") {
            Some(Arch::Amd64)
        } else if cfg!(target_arch = "aarch64") {
            Some(Arch::Arm64)
        } else {
            None
        }
    }

    /// The name the dispatch files of go/ and the go command give the architecture, which is the name
    /// `--print-rule` takes.
    fn name(self) -> &'static str {
        match self {
            Arch::Amd64 => "amd64",
            Arch::Arm64 => "arm64",
        }
    }

    /// The architecture of a name from the command line, in either spelling of either name, because
    /// the go command prints one and the C toolchain the other.
    fn of_name(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "amd64" | "x86_64" => Ok(Arch::Amd64),
            "arm64" | "aarch64" => Ok(Arch::Arm64),
            other => Err(format!(
                "--print-rule takes amd64 or arm64, not \"{other}\": the two architectures the \
                 dispatch of this package serves"
            )),
        }
    }

    /// The tables of the architecture, by the names its dispatch file gives them. A run that served
    /// none of them read no dispatch at all, which the tool cannot tell from a machine that serves
    /// none of them.
    fn tables(self) -> &'static [&'static str] {
        match self {
            Arch::Amd64 => &["gfni512", "gfni256", "avx512bw", "avx2"],
            Arch::Arm64 => &["sve256", "neon", "nosha3"],
        }
    }
}

/// The instruction sets a codec of the run may run, which is what the rule of upstream gates the kernel
/// families of the machine on. Both halves of it come out of the binaries of the run rather than out of
/// a second statement of the choice. The fields of the machine are the line that the `TestMain` of
/// upstream prints for the very binary of the timing run. That line names the option state the CPU left
/// upstream in. The ternary XOR of SHA3 comes from the dispatch tables that the binary of go/ reported
/// ready, because the kernels of the first two arm64 tables hold the ternary XOR.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Isa {
    /// `useAVX2` of upstream: the nibble shuffles of AVX2.
    pub avx2: bool,
    /// `useAVX512` of upstream, which the option of GFNI names beside its own.
    pub avx512: bool,
    /// `useAvx512GFNI` of upstream: the affine transform on the 512-bit registers.
    pub gfni512: bool,
    /// `useAvxGNFI` of upstream: the same transform on the 256-bit registers.
    pub avx_gfni: bool,
    /// `useNEON` of upstream: the vector registers of Advanced SIMD.
    pub neon: bool,
    /// `useSVE` of upstream. The `init` of its arm64 file takes that option away again from a core whose
    /// vectors are 128 bits wide. On such a core the same kernels run faster on NEON.
    pub sve: bool,
    /// The ternary XOR of the SHA3 extension, which is what `neonEOR3` of the arm64 file of upstream
    /// stands for, and which `-no-sha3` takes away from both trees.
    pub sha3: bool,
}

impl Isa {
    /// The machine of the run. The option state of upstream comes from the line the binary of that tree
    /// printed for itself, and that state is what the column of upstream is about. The ternary XOR of the
    /// SHA3 extension comes from the dispatch tables that the binary of go/ served, because the kernels
    /// of that table hold it. A run whose binary printed no line leaves the tables of this package to
    /// name the machine, since those tables ask the CPU for the same features. A run that named neither
    /// answers nothing, which the tool reports rather than guesses past.
    fn of_machine(
        arch: Arch,
        using: Option<&str>,
        tables: &[String],
        no_sha3: bool,
    ) -> Option<Self> {
        let ready = Isa::of_ready_tables(arch, tables);
        let mut isa = match using {
            Some(line) => {
                let read = Isa::of_using_line(line);
                if !read.known() && !ready.known() {
                    return None;
                }
                read
            }
            None => {
                if !ready.known() {
                    return None;
                }
                ready
            }
        };
        isa.sha3 = ready.sha3 && !no_sha3;
        Some(isa)
    }

    /// Whether anything the rule reads stands, which is what tells a machine that runs the portable
    /// kernel of both packages from a run that named nothing at all.
    fn known(&self) -> bool {
        self.avx2
            || self.avx512
            || self.gfni512
            || self.avx_gfni
            || self.neon
            || self.sve
            || self.sha3
    }

    /// The option state of upstream, from the words of `cpuOptions` that the `TestMain` of its own
    /// package prints: `AVX2`, `AVX512+GFNI`, `ARM+NEON` and the rest. A line that names none of them is
    /// the line of a machine that runs the portable kernel of neither architecture, which is a state of
    /// nothing.
    fn of_using_line(line: &str) -> Self {
        let mut isa = Isa::default();
        for word in line.split(',').map(str::trim) {
            match word {
                "AVX2" => isa.avx2 = true,
                "AVX512" => isa.avx512 = true,
                "AVX512+GFNI" => isa.gfni512 = true,
                "AVX+GFNI" => isa.avx_gfni = true,
                // cpuOptions names the scalable vector extension or Advanced SIMD, never both. The
                // option of NEON takes that extension away with it, so the extension on the line means
                // that both of the fields of upstream stand.
                "ARM+SVE" => {
                    isa.sve = true;
                    isa.neon = true;
                }
                "ARM+NEON" => isa.neon = true,
                _ => {}
            }
        }
        isa
    }

    /// The machine that the dispatch tables of this package saw, from the lines the test of the listing
    /// wrote for the tables the CPU served. The two tables whose kernels hold the ternary XOR are ready only
    /// where the CPU reports that extension. The first of those two also asks for SVE registers of 256
    /// bits, on which upstream runs its SVE kernels. The last table of arm64 is ready whatever the CPU
    /// reports.
    /// Every table of amd64 multiplies on the register file that AVX2 brings, and the two of GFNI ask
    /// the CPU for that extension beside it. That extension is what the rule of upstream gates its
    /// families on.
    fn of_ready_tables(arch: Arch, tables: &[String]) -> Self {
        let known = arch.tables();
        let mut isa = Isa::default();
        for name in tables {
            if !known.contains(&name.as_str()) {
                continue;
            }
            match name.as_str() {
                "sve256" => {
                    isa.neon = true;
                    isa.sha3 = true;
                    isa.sve = true;
                }
                "neon" => {
                    isa.neon = true;
                    isa.sha3 = true;
                }
                "nosha3" => isa.neon = true,
                "gfni512" => {
                    isa.avx2 = true;
                    isa.avx512 = true;
                    isa.gfni512 = true;
                }
                "gfni256" => {
                    isa.avx2 = true;
                    isa.avx_gfni = true;
                }
                "avx512bw" => {
                    isa.avx2 = true;
                    isa.avx512 = true;
                }
                _ => isa.avx2 = true,
            }
        }
        isa
    }

    /// Every kernel family of the architecture standing. `--print-rule` reads the rule on this machine.
    /// The print states the rule. The rule of a machine that lacks a family is that rule with the
    /// answers of that family replaced by the ones below it. The scalable vector extension stays out.
    /// The `init` of the arm64 file of upstream takes that extension away from the cores whose vectors
    /// are 128 bits wide. Those are the cores this package writes its NEON kernels for, and no row of
    /// the grid asks for the scalable vector extension.
    fn all_available(arch: Arch) -> Self {
        match arch {
            Arch::Amd64 => Isa {
                avx2: true,
                avx512: true,
                gfni512: true,
                avx_gfni: true,
                neon: false,
                sve: false,
                sha3: false,
            },
            Arch::Arm64 => Isa {
                avx2: false,
                avx512: false,
                gfni512: false,
                avx_gfni: false,
                neon: true,
                sve: false,
                sha3: true,
            },
        }
    }

    /// The instruction sets that stand, in the words of the line of upstream that named them, which is
    /// what the report prints as the machine the rule read.
    fn names(&self) -> Vec<&'static str> {
        let mut names = Vec::new();
        for (standing, name) in [
            (self.avx2, "AVX2"),
            (self.avx512, "AVX512"),
            (self.gfni512, "AVX512+GFNI"),
            (self.avx_gfni, "AVX+GFNI"),
            (self.sve, "ARM+SVE"),
            (self.neon, "ARM+NEON"),
            (self.sha3, "SHA3"),
        ] {
            if standing {
                names.push(name);
            }
        }
        if names.is_empty() {
            names.push("pure Go");
        }
        names
    }

    /// The state of a codec of one option set of the rows. That is the state of the machine with the
    /// options of the set applied, in the order the rows hand them to `New`. An option of upstream
    /// decides more fields than the option of this package that shares its name does. `WithGFNI` of
    /// upstream names the 512-bit transform and nothing else. `WithAVX512` takes that transform away
    /// beside its own registers. That is why the state of a set is not the table of go/ of the same
    /// name read back.
    fn of_set(&self, set: &str) -> Result<Self, String> {
        let mut isa = *self;
        match set {
            // The rows of BenchmarkBlock and of BenchmarkReconstruct carry no instruction set option at
            // all. This is also the widest set of BenchmarkISA, which leaves every option at the state
            // the CPU of the run left it in.
            "" | "gfni512" => {}
            // WithGFNI(false), WithAVXGFNI(false).
            "avx512bw" => {
                isa.gfni512 = false;
                isa.avx_gfni = false;
            }
            // WithAVX512(false), WithGFNI(false), WithAVXGFNI(false).
            "avx2" => {
                isa.avx512 = false;
                isa.gfni512 = false;
                isa.avx_gfni = false;
            }
            // WithAVX512(false), WithGFNI(false), which leave the transform of the 256-bit registers.
            "gfni256" => {
                isa.avx512 = false;
                isa.gfni512 = false;
            }
            other => {
                return Err(format!(
                "the row of the option set {other} is no row of the table: the sets of the rows \
                     are gfni512, avx512bw, avx2 and gfni256"
            ))
            }
        }
        Ok(isa)
    }
}

/// The limits of the generated kernels of upstream. `codeGenMinSize` and `codeGenMinShards` are the
/// gates the coding path of upstream sets for the bytes of a shard and the count of shards of a
/// coding. `codeGenMaxInputs` and `codeGenMaxOutputs` are the widest coding that the generated switch
/// of each architecture holds kernels for.
const CODE_GEN_MIN_SIZE: usize = 64;
const CODE_GEN_MIN_SHARDS: usize = 3;
const CODE_GEN_MAX_INPUTS: usize = 10;
const CODE_GEN_MAX_OUTPUTS: usize = 10;

/// The option sets of the rows of `BenchmarkISA`, in the order of `isaBenchSets` of
/// go/isa_bench_test.go, whose four CPUs the rule reads the same rows on.
const ISA_SETS: [&str; 4] = ["gfni512", "avx512bw", "avx2", "gfni256"];

/// The bytes of the block of a row, which `benchBlock` of go/block_test.go divides by the data shards
/// of the shape for the shard size of every row of the grid.
const BENCH_BLOCK: usize = 1 << 20;

/// The gates that every generated kernel of upstream stands behind. The shard size is at least 64
/// bytes, and the coding is at least three shards in all. The coding holds at most ten inputs and ten
/// outputs, because the generated switches hold kernels for no wider coding.
fn code_gen_limits(bytes: usize, inputs: usize, outputs: usize) -> bool {
    bytes >= CODE_GEN_MIN_SIZE
        && inputs + outputs >= CODE_GEN_MIN_SHARDS
        && inputs <= CODE_GEN_MAX_INPUTS
        && outputs <= CODE_GEN_MAX_OUTPUTS
}

/// The kernel of the affine transform that upstream runs for a coding of the shape, and nothing where
/// it runs none. This is the choice `canGFNI` of upstream makes for the machine of the run. The widest
/// kernels stand behind `useAvx512GFNI` alone, and the narrower ones stand behind `useAvxGNFI`. The
/// switch of arm64 answers nothing, because that architecture holds no kernel of the affine transform.
fn gfni_kernel(
    arch: Arch,
    isa: Isa,
    inputs: usize,
    outputs: usize,
    bytes: usize,
) -> Option<&'static str> {
    if arch != Arch::Amd64 || !code_gen_limits(bytes, inputs, outputs) {
        return None;
    }
    if isa.gfni512 {
        return Some("gfni");
    }
    if isa.avx_gfni {
        return Some("avx-gfni");
    }
    None
}

/// The generated kernel of the shape that upstream runs where no kernel of the affine transform serves
/// it, and nothing where it runs none. This is `hasCodeGen` of the generated switch of each
/// architecture. On amd64 the answer is the nibble shuffles of AVX2, because `useAVX2` is the whole of
/// the choice of that switch. The switch of amd64 holds no kernel of the 512-bit registers. On arm64 the
/// answer is the scalable vector extension where the option of that extension stands, and the nibble
/// shuffles of Advanced SIMD otherwise. The kernels of those shuffles take the ternary XOR of SHA3 from
/// the CPU and never from an option.
fn code_gen_kernel(
    arch: Arch,
    isa: Isa,
    inputs: usize,
    outputs: usize,
    bytes: usize,
) -> Option<&'static str> {
    if !code_gen_limits(bytes, inputs, outputs) {
        return None;
    }
    match arch {
        Arch::Amd64 => {
            if isa.avx2 {
                Some("avx2")
            } else {
                None
            }
        }
        Arch::Arm64 => {
            if isa.sve {
                return Some("sve");
            }
            if !isa.neon {
                return None;
            }
            Some(if isa.sha3 { "neon3" } else { "neon" })
        }
    }
}

/// The rule of upstream: the kernels its package runs for a coding of `inputs` by `outputs` at `bytes`
/// bytes to the shard. The machine of that run is of `arch`, whose options stand as the set `set` leaves
/// them.
///
/// This is the rule that the coding path of upstream answers with for one goroutine, which is what
/// every row of the grid is. It answers the kernel of the affine transform where `canGFNI` of the
/// switch of amd64 serves the shape. It answers the generated kernel of the shape where `hasCodeGen`
/// of the switch of the architecture serves it. Where neither serves the coding and the coding is wide
/// enough to split, it answers the groups of those kernels for the parts of that split.
/// Otherwise it answers the multiply per shard of `galMulSlice`. That multiply is all that a
/// coding below the limits of the generated kernels runs. The 1 by 1 of a shape of one data shard and
/// one parity shard is such a coding. A coding whose shard is no whole count of the 64 byte passes of
/// its kernel runs that multiply over the rest of the shard beside its kernels. `upstream_tail` marks
/// that rest.
pub(crate) fn upstream_method(
    arch: Arch,
    machine: Isa,
    set: &str,
    inputs: usize,
    outputs: usize,
    bytes: usize,
) -> Result<String, String> {
    let isa = machine.of_set(set)?;
    let shape = format!("{inputs}x{outputs}");
    if let Some(family) = gfni_kernel(arch, isa, inputs, outputs, bytes) {
        return Ok(format!("{family} {shape}{}", upstream_tail(bytes)));
    }
    if let Some(family) = code_gen_kernel(arch, isa, inputs, outputs, bytes) {
        return Ok(format!("{family} {shape}{}", upstream_tail(bytes)));
    }
    if inputs + outputs > CODE_GEN_MIN_SHARDS {
        let wide = gfni_kernel(arch, isa, CODE_GEN_MAX_INPUTS, CODE_GEN_MAX_OUTPUTS, bytes)
            .or_else(|| {
                code_gen_kernel(arch, isa, CODE_GEN_MAX_INPUTS, CODE_GEN_MAX_OUTPUTS, bytes)
            });
        if let Some(family) = wide {
            return Ok(format!(
                "{family} groups {}{}",
                group_shapes(inputs, outputs),
                upstream_tail(bytes)
            ));
        }
    }
    Ok(format!("multiply {shape}"))
}

/// The marker of the bytes a generated kernel of upstream leaves below its last whole pass. Every
/// generated kernel of either architecture returns the count it coded rounded down to a multiple of
/// `codeGenMinSize`. `codeSomeShards` codes that rest with the multiply of one shard at a time. A
/// coding of a shard that is no whole count of such passes runs both the kernel and that multiply. A
/// coding of a whole count is left unmarked. A coding below the limits of the kernels needs no marker,
/// because it runs nothing but that multiply.
fn upstream_tail(bytes: usize) -> &'static str {
    if bytes % CODE_GEN_MIN_SIZE == 0 {
        ""
    } else {
        " +multiply"
    }
}

/// The shape of every part that the splitting of a coding wider than the generated kernels covers. The
/// inputs stand in sets of at most ten, each of them against the outputs in sets of at most ten. That
/// is the order of the two loops of `codeSomeShards`.
fn group_shapes(inputs: usize, outputs: usize) -> String {
    let mut parts = Vec::new();
    for input in (0..inputs).step_by(CODE_GEN_MAX_INPUTS) {
        let inputs = CODE_GEN_MAX_INPUTS.min(inputs - input);
        for output in (0..outputs).step_by(CODE_GEN_MAX_OUTPUTS) {
            let outputs = CODE_GEN_MAX_OUTPUTS.min(outputs - output);
            parts.push(format!("{inputs}x{outputs}"));
        }
    }
    parts.join("+")
}

/// The shapes of the grid, in the order of `benchMinIOShapes` of go/block_test.go. A shape has 1 to 15
/// data shards and 1 to 8 parity shards. A shape has no more parity shards than data shards and at most
/// 16 shards in all.
pub(crate) fn grid_shapes() -> Vec<(usize, usize)> {
    let mut shapes = Vec::new();
    for data in 1..=15usize {
        for parity in 1..=8usize {
            if parity > data || data + parity > 16 {
                continue;
            }
            shapes.push((data, parity));
        }
    }
    shapes
}

/// The bytes to the shard of the block of a row. That is the block divided by the data shards and
/// rounded up. `benchShardSize` of go/block_test.go gives that size to every row, and `minioShapeSizes`
/// of the records of the shapes gives it as the last size of a shape.
fn bench_shard_size(data: usize) -> usize {
    BENCH_BLOCK.div_ceil(data)
}

/// The rebuild cases of a shape, in the order of `reconstructCases` of go/block_test.go and with the
/// count of shards each writes. The cases that lose more shards than the shape has parity are left out.
/// So is a case that loses the same shards, through the same call, as a case kept before it. The dataP
/// of a shape of one parity shard loses the shard that its data1 loses.
fn grid_rebuild_cases(data: usize, parity: usize) -> Vec<(&'static str, usize)> {
    let mut cases: Vec<(&'static str, usize)> = Vec::new();
    let mut kept: Vec<(Vec<usize>, bool)> = Vec::new();
    for (name, lost, data_only) in grid_rebuild_prototypes(data, parity) {
        if !bench_rebuild_fits(data, parity, &lost, data_only) {
            continue;
        }
        if kept
            .iter()
            .any(|(other, only)| *only == data_only && *other == lost)
        {
            continue;
        }
        let outputs = lost.len();
        kept.push((lost, data_only));
        cases.push((name, outputs));
    }
    cases
}

/// The four lost shard sets of `reconstructCases`, as a shape of the grid sees them. An entry holds the
/// name of the case, the shard indices it drops, and whether the call is ReconstructData or Reconstruct.
/// The call of ReconstructData names no parity shard.
fn grid_rebuild_prototypes(data: usize, parity: usize) -> Vec<(&'static str, Vec<usize>, bool)> {
    vec![
        ("data1", vec![0], true),
        ("dataP", (0..parity).collect(), true),
        ("heal1", vec![data], false),
        ("heal2", vec![0, data], false),
    ]
}

/// Whether a shape can rebuild the lost shards of a case, which is `benchRebuildFits` of
/// go/block_test.go. The case loses no more shards than the shape has parity. Every lost index is a
/// shard of the shape. A call that only wants the data of the block loses no parity shard.
fn bench_rebuild_fits(data: usize, parity: usize, lost: &[usize], data_only: bool) -> bool {
    lost.len() <= parity
        && lost
            .iter()
            .all(|index| *index < data + parity && !(data_only && *index >= data))
}

/// The four calls of `isaBenchCalls` of go/isa_bench_test.go, by the name a row of them carries and the
/// count of shards it reports as unread.
const ISA_CALLS: [(&str, usize); 4] = [
    ("split", 0),
    ("encode", 0),
    ("reconstruct", 1),
    ("reconstructdata", 4),
];

/// Whether a call of `ISA_CALLS` has a row for a shape, which is `isaBenchFits` of
/// go/isa_bench_test.go. A call that reports shards as unread rebuilds as many shards as it names. No
/// shape rebuilds past the count of its parity shards, and such a call names no shard the shape does not
/// have.
fn isa_call_fits(lost: usize, data: usize, parity: usize) -> bool {
    lost == 0 || (lost <= parity && lost <= data)
}

/// The row of the grid a benchmark name states, as the rule of upstream reads it. The struct holds the
/// option set the rows of the name carry, the bytes to the shard of its block, and the coding the call
/// behind them makes. That coding is nothing where the call codes no shard, which is the Split of a
/// block.
#[derive(Debug)]
struct Row<'a> {
    set: &'a str,
    bytes: usize,
    coding: Option<(usize, usize)>,
}

/// The row behind a benchmark name, and nothing for a name that is no row of the grid. The rule is a
/// rule of one goroutine over the whole of a shard. A row of the goroutines that the tuning picks has no
/// answer from the rule. The same holds for a row of `BenchmarkAPI` and for a row of a kernel table of
/// one shard size.
fn rule_row(name: &str) -> Option<Row<'static>> {
    let mut parts = name.split('/');
    match parts.next()? {
        "BenchmarkBlock" => {
            let (data, parity) = shape_of(parts.next()?)?;
            Some(Row {
                set: "",
                bytes: bench_shard_size(data),
                coding: Some((data, parity)),
            })
        }
        "BenchmarkReconstruct" => {
            let (data, parity) = shape_of(parts.next()?)?;
            let outputs = match parts.next()? {
                "data1" | "heal1" => 1,
                "dataP" => parity,
                "heal2" => 2,
                _ => return None,
            };
            Some(Row {
                set: "",
                bytes: bench_shard_size(data),
                coding: Some((data, outputs)),
            })
        }
        "BenchmarkISA" => {
            // The set of a row names one of the four CPUs of the table. The name of the list is the name
            // the row carries. That keeps the Row of the rule free of the caller's string.
            let name = parts.next()?;
            let set = *ISA_SETS.iter().find(|set| **set == name)?;
            let call = parts.next()?;
            let (data, parity) = shape_of(parts.next()?)?;
            if parts.next()? != "g1" {
                return None;
            }
            let lost = ISA_CALLS
                .iter()
                .find(|(name, _)| *name == call)
                .map(|(_, lost)| *lost)?;
            if !isa_call_fits(lost, data, parity) {
                return None;
            }
            // The Split of a block codes no shard at all, and the Encode of one writes the parity of
            // the shape. A rebuild writes the shards it named as unread.
            let coding = match call {
                "split" => None,
                "encode" => Some((data, parity)),
                _ => Some((data, lost)),
            };
            Some(Row {
                set,
                bytes: bench_shard_size(data),
                coding,
            })
        }
        _ => None,
    }
}

/// The shape of a part of a benchmark name, `8x4` of `BenchmarkBlock/8x4`.
fn shape_of(name: &str) -> Option<(usize, usize)> {
    let (data, parity) = name.split_once('x')?;
    Some((data.parse().ok()?, parity.parse().ok()?))
}

/// The rows of the grid in the order of the listing of the package. That is the order `--print-rule`
/// walks. The rows of a shape are the encode of the shape, its rebuild cases, and the calls of every
/// option set at one goroutine.
fn grid_rows() -> Vec<(String, Row<'static>)> {
    let mut rows = Vec::new();
    for (data, parity) in grid_shapes() {
        let shape = format!("{data}x{parity}");
        let bytes = bench_shard_size(data);
        rows.push((
            format!("BenchmarkBlock/{shape}"),
            Row {
                set: "",
                bytes,
                coding: Some((data, parity)),
            },
        ));
        for (case, outputs) in grid_rebuild_cases(data, parity) {
            rows.push((
                format!("BenchmarkReconstruct/{shape}/{case}"),
                Row {
                    set: "",
                    bytes,
                    coding: Some((data, outputs)),
                },
            ));
        }
        for set in ISA_SETS {
            for (call, lost) in ISA_CALLS {
                if !isa_call_fits(lost, data, parity) {
                    continue;
                }
                rows.push((
                    format!("BenchmarkISA/{set}/{call}/{shape}/g1"),
                    Row {
                        set,
                        bytes,
                        coding: if call == "split" {
                            None
                        } else if call == "encode" {
                            Some((data, parity))
                        } else {
                            Some((data, lost))
                        },
                    },
                ));
            }
        }
    }
    rows
}

/// What `--print-rule` writes. The print states the rule of upstream for every shape of the grid and
/// every option set of the rows. The print uses the lines the test of the listing writes for the method
/// of the package of go/. The two columns of the comparison read side by side.
fn print_rule(arch: &str, x: &Out) -> Result<(), String> {
    let arch = Arch::of_name(arch)?;
    let machine = Isa::all_available(arch);
    x.plain(&format!(
        "the rule of upstream on {} with every kernel family of the architecture standing:",
        arch.name()
    ));
    for (name, row) in grid_rows() {
        let method = match row.coding {
            None => String::from("no coding"),
            Some((inputs, outputs)) => {
                upstream_method(arch, machine, row.set, inputs, outputs, row.bytes)?
            }
        };
        x.plain(&format!("{METHOD_PREFIX}{name}\t{method}"));
    }
    Ok(())
}

/// The columns of the report: the three cells of each tree beside its median, the quotient of the two
/// medians, and the method of each of the two trees. The head of the last column says that no run put
/// the number in it.
fn report_head(base: &Tree, current: &Tree) -> Vec<String> {
    let mut head = vec![String::from("benchmark")];
    for t in [base, current] {
        head.push(format!("{} MB/s", t.label));
        head.push(format!("{} min", t.label));
        head.push(format!("{} max", t.label));
    }
    head.push(String::from("ratio"));
    head.push(format!("method of {}", current.label));
    head.push(format!("method of {} (by rule)", base.label));
    head
}

/// The rows of the report. A row holds the cells of the table of the run with the two methods of the row
/// beside them. A column that has nothing to say about the row holds a dash.
fn report_rows(
    names: &[String],
    base: &Tree,
    current: &Tree,
    listing: &Listing,
    arch: Arch,
    machine: Isa,
) -> Result<Vec<Vec<String>>, String> {
    let mut rows = Vec::with_capacity(names.len());
    for name in names {
        let empty: Vec<f64> = Vec::new();
        let b = bench_stats(base.values.get(name).unwrap_or(&empty));
        let c = bench_stats(current.values.get(name).unwrap_or(&empty));
        let mut cells = vec![name.clone()];
        cells.extend(stat_cells(b));
        cells.extend(stat_cells(c));
        cells.push(ratio(b, c));
        cells.push(
            listing
                .methods
                .get(name)
                .cloned()
                .unwrap_or_else(|| NO_CELL.to_string()),
        );
        cells.push(rule_method(name, arch, machine)?);
        rows.push(cells);
    }
    Ok(rows)
}

/// The method of upstream of a row. That is the rule of the architecture read on the coding behind the
/// name. A row the rule is no rule of holds a dash.
fn rule_method(name: &str, arch: Arch, machine: Isa) -> Result<String, String> {
    let Some(row) = rule_row(name) else {
        return Ok(NO_CELL.to_string());
    };
    match row.coding {
        None => Ok(String::from("no coding")),
        Some((inputs, outputs)) => {
            upstream_method(arch, machine, row.set, inputs, outputs, row.bytes)
        }
    }
}

/// The quotient of the medians of the two trees, which is the number a comparison is read for. Nothing
/// for a row that one of the trees did not time, or that it timed at no bytes at all.
fn ratio(base: BenchStat, current: BenchStat) -> String {
    if base.runs == 0 || current.runs == 0 || base.median <= 0.0 {
        return NO_CELL.to_string();
    }
    format!("{:.3}", current.median / base.median)
}

/// The lines above the table of the report. Those lines state what the run did and what the two columns
/// of methods rest on. The table is then readable without the source of the tool beside it.
fn report_intro(
    cmd: &BenchCmd,
    arch: Arch,
    machine: &Isa,
    base: &Tree,
    current: &Tree,
    listing: &Listing,
) -> String {
    let mut doc = format!("# bench: {} against {}\n\n", current.label, base.label);
    for line in [
        format!(
            "* Filter `{}`, {} {} of each tree, {}.",
            cmd.filter,
            cmd.count,
            plural(cmd.count, "run"),
            pin(cmd.cpu)
        ),
        format!(
            "* Grid: {}. -no-sha3: {}.",
            if cmd.grid { "on, the 64 shapes of a MinIO erasure set at one goroutine" } else { "off" },
            if cmd.no_sha3 { "on" } else { "off" }
        ),
        format!(
            "* Architecture `{}`, the instruction sets of upstream as its own binary named them: `{}`.",
            arch.name(),
            base.using.clone().unwrap_or_else(|| String::from("none"))
        ),
        format!(
            "* The machine the rule read, which is that line beside the ternary XOR of the SHA3 \
             extension: `{}`.",
            machine.names().join(", ")
        ),
        format!(
            "* The dispatch tables of {} that the CPU served: {}.",
            current.dir,
            if listing.tables.is_empty() {
                NO_CELL.to_string()
            } else {
                listing.tables.join(", ")
            }
        ),
        format!(
            "* The column `method of {}` is what the dispatch of the package ran, read out of the \
             codec of the row by the test `{}` of the package.",
            current.label, METHOD_TEST
        ),
        format!(
            "* The column `method of {} (by rule)` is no measurement. It is `upstream_method` of \
             `rust/xtask/src/bench.rs`, which is the rule that the coding path of the package \
             of Klaus Post answers with for one goroutine, answering on the architecture, the \
             option set and the shape of the row. The machine it answers on is the line above, \
             which the binary of that tree printed for itself, beside the ternary XOR of the \
             SHA3 extension as the dispatch of this package reported it.",
            base.label
        ),
        String::from("* A method of go/ ends in `+masked` or in `+portable` where the bytes one shard holds are no whole count of the passes of its kernel: the masked kernel of the row writes those bytes in the first case, and the portable kernel writes them in the second. A method of upstream ends in `+multiply` where the same bytes go to the multiply of one shard at a time beside the kernels."),
        String::from("* A row of goroutines that the tuning picks, or of any benchmark outside the grid, holds a dash in both columns."),
    ] {
        doc.push_str(&format!("{line}\n"));
    }
    doc.push('\n');
    doc
}

/// A table of the report as Markdown: the head, a line of dashes, and one line per row.
fn markdown_table(head: &[String], rows: &[Vec<String>]) -> String {
    let mut doc = markdown_row(head);
    doc.push_str(&markdown_row(
        &head.iter().map(|_| String::from("---")).collect::<Vec<_>>(),
    ));
    for r in rows {
        doc.push_str(&markdown_row(r));
    }
    doc
}

/// One line of a Markdown table.
fn markdown_row(cells: &[String]) -> String {
    let mut line = String::from("|");
    for cell in cells {
        line.push(' ');
        line.push_str(cell);
        line.push_str(" |");
    }
    line.push('\n');
    line
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::Color;

    /// What one run of a test binary of `go test -bench` writes. The output holds three benchmarks with
    /// their MB/s, one benchmark that reports no bytes and no MB/s, and one benchmark that is skipped.
    /// The names carry the parallelism behind them, and every name is padded to the width of the widest
    /// one. The lines around the benchmarking itself stand too. The shape of the lines is that of the
    /// real binary of the package.
    const BENCH_OUTPUT: &str = "goos: windows\r\n\
        goarch: amd64\r\n\
        pkg: github.com/klauspost/reedsolomon\r\n\
        cpu: Intel(R) Xeon(R) W5-2455X\r\n\
        BenchmarkGF256Kernel/4x4/avo/4096-12         \t  573148\t   1802 ns/op\t8934.55 MB/s\t       0 B/op\t       0 allocs/op\r\n\
        BenchmarkGF256Kernel/4x4/mlir/4096-12        \t  601240\t   1712 ns/op\t9408.12 MB/s\t       0 B/op\t       0 allocs/op\r\n\
        BenchmarkGF256Kernel/4x4/avo/87360-12        \t   29480\t  40231 ns/op\t17344.20 MB/s\t       0 B/op\t       0 allocs/op\r\n\
        BenchmarkWithoutBytes-12                     \t 1000000\t   100.5 ns/op\t       0 B/op\t       0 allocs/op\r\n\
        --- SKIP: BenchmarkSkipped-12 (0.00s)\r\n\
        PASS\r\n\
        ok  \tgithub.com/klauspost/reedsolomon\t5.021s\r\n";

    /// Reads the fixed output above and checks the names and the numbers of the benchmarks it holds. The
    /// parallelism and the padding of a name are gone. The numbers are those of the line.
    #[test]
    fn the_output_of_a_run_gives_the_name_and_the_megabytes_of_each_benchmark() {
        let got = parse_bench_output(BENCH_OUTPUT);
        let want = [
            ("BenchmarkGF256Kernel/4x4/avo/4096", 8934.55),
            ("BenchmarkGF256Kernel/4x4/mlir/4096", 9408.12),
            ("BenchmarkGF256Kernel/4x4/avo/87360", 17344.20),
        ];
        assert_eq!(got.len(), want.len(), "{got:?}");
        for (i, (name, v)) in want.iter().enumerate() {
            assert_eq!(got[i].name, *name, "benchmark {i}");
            assert_eq!(got[i].mbps, *v, "benchmark {i}");
        }
    }

    /// Reads the same lines where a tool wrote spaces instead of tabs, the way the table of
    /// `go test -bench` looks when it is copied out of a terminal.
    #[test]
    fn the_output_of_a_run_reads_with_spaces_in_place_of_tabs() {
        let got = parse_bench_output(&BENCH_OUTPUT.replace('\t', " "));
        assert_eq!(got.len(), 3, "{got:?}");
        assert_eq!(got[2].name, "BenchmarkGF256Kernel/4x4/avo/87360");
        assert_eq!(got[2].mbps, 17344.20);
    }

    /// Checks the median, the smallest and the largest of the runs of one benchmark, for an odd and an
    /// even number of runs.
    #[test]
    fn the_stats_of_a_benchmark_hold_the_median_the_smallest_and_the_largest() {
        let odd = bench_stats(&[9000.0, 8000.0, 8500.0, 8200.0, 8100.0]);
        assert_eq!(
            (odd.median, odd.min, odd.max, odd.runs),
            (8200.0, 8000.0, 9000.0, 5)
        );
        let even = bench_stats(&[8000.0, 9000.0, 8000.0, 10000.0]);
        assert_eq!(
            (even.median, even.min, even.max, even.runs),
            (8500.0, 8000.0, 10000.0, 4)
        );
        let one = bench_stats(&[8000.0]);
        assert_eq!(
            (one.median, one.min, one.max, one.runs),
            (8000.0, 8000.0, 8000.0, 1)
        );
        let none = bench_stats(&[]);
        assert_eq!((none.median, none.runs), (0.0, 0));
        assert_eq!(mbps(8000.0, 0), "-");
        assert_eq!(mbps(8000.0, 1), "8000.00");
    }

    /// Checks the arguments of one run of a test binary: no test of the package runs, the filter of the
    /// benchmarks is passed on, and each run holds one iteration.
    #[test]
    fn a_run_names_no_test_the_filter_and_one_iteration() {
        assert_eq!(
            bench_args("BenchmarkGF256Kernel").join(" "),
            format!("-test.run={NO_TEST} -test.bench=BenchmarkGF256Kernel -test.count=1")
        );
    }

    /// A command of the tests of the grid: no tree of its own, so that only the flags of the grid mode
    /// decide what its runs are handed.
    fn bench_cmd(grid: bool, no_sha3: bool) -> BenchCmd {
        BenchCmd {
            base: String::from(UPSTREAM),
            out: String::new(),
            package: String::new(),
            filter: String::from(DEFAULT_FILTER),
            count: 1,
            cpu: -1,
            tags: String::new(),
            work: String::new(),
            grid,
            no_sha3,
            report: String::new(),
            print_rule: String::new(),
        }
    }

    /// Says that the flags of the grid mode reach the run of a test binary behind the arguments of the
    /// filter. A run without the mode is the run it always was.
    #[test]
    fn the_flags_of_the_grid_mode_join_the_arguments_of_a_run() {
        assert_eq!(
            bench_cmd(false, false).run_args().join(" "),
            "-test.run=xtask_no_test -test.bench=BenchmarkBlock -test.count=1"
        );
        assert_eq!(
            bench_cmd(true, false).run_args().join(" "),
            "-test.run=xtask_no_test -test.bench=BenchmarkBlock -test.count=1 -grid"
        );
        assert_eq!(
            bench_cmd(true, true).run_args().join(" "),
            "-test.run=xtask_no_test -test.bench=BenchmarkBlock -test.count=1 -grid -no-sha3"
        );
    }

    /// The machine of every rule test. That machine has every kernel family of the architecture standing,
    /// which is what `--print-rule` reads. The rule of a machine that lacks a family is that rule with
    /// the answers of that family gone.
    fn machine(arch: Arch) -> Isa {
        Isa::all_available(arch)
    }

    /// Says what the rule of amd64 answers for the shapes of the grid under the option set that names no
    /// instruction set. The rule answers the widest kernel of the affine transform for a coding the
    /// generated kernels serve. It answers the groups of those kernels for a coding wider than ten
    /// inputs. Where a coding stands below the limits of them, the rule answers the multiply of the whole
    /// coding.
    #[test]
    fn the_rule_of_amd64_names_the_kernel_of_a_coding() {
        let arch = Arch::Amd64;
        let bytes = 1 << 16;
        let plain = |i: usize, o: usize| {
            upstream_method(arch, machine(arch), "", i, o, bytes)
                .expect("the rule answers the shape")
        };
        assert_eq!(plain(1, 1), "multiply 1x1");
        assert_eq!(plain(2, 1), "gfni 2x1");
        assert_eq!(plain(8, 4), "gfni 8x4");
        assert_eq!(plain(10, 10), "gfni 10x10");
        assert_eq!(plain(11, 4), "gfni groups 10x4+1x4");
        assert_eq!(plain(12, 4), "gfni groups 10x4+2x4");
        assert_eq!(plain(15, 8), "gfni groups 10x8+5x8");
    }

    /// Says that the four option sets of the rows of `BenchmarkISA` leave upstream what their options of
    /// the same names leave it. The sets that take GFNI away reach the nibble shuffles of AVX2. Those
    /// shuffles are the only generated kernels that the switch of amd64 holds. The set that keeps the
    /// narrower GFNI reaches the kernels of that family.
    #[test]
    fn the_option_sets_of_the_rows_walk_down_the_kernels_of_amd64() {
        let arch = Arch::Amd64;
        let bytes = 1 << 16;
        let mut rows = Vec::new();
        for set in ISA_SETS {
            rows.push((
                set.to_string(),
                upstream_method(arch, machine(arch), set, 8, 4, bytes).expect("a known set"),
            ));
        }
        assert_eq!(
            rows,
            [
                (String::from("gfni512"), String::from("gfni 8x4")),
                (String::from("avx512bw"), String::from("avx2 8x4")),
                (String::from("avx2"), String::from("avx2 8x4")),
                (String::from("gfni256"), String::from("avx-gfni 8x4")),
            ]
        );
    }

    /// Says that the rule of arm64 names the ternary XOR of the SHA3 extension when the machine has that
    /// XOR. The rule leaves the XOR out when the run took it away, which is what `-no-sha3` does to both
    /// trees. The option of the scalable vector extension is the only way to that family of kernels. No
    /// row of the grid asks for that option.
    #[test]
    fn the_rule_of_arm64_names_the_kernels_of_advanced_simd() {
        let arch = Arch::Arm64;
        let bytes = 1 << 16;
        let with = |sha3: bool, sve: bool, i: usize, o: usize| {
            let mut isa = machine(arch);
            isa.sha3 = sha3;
            isa.sve = sve;
            upstream_method(arch, isa, "avx2", i, o, bytes).expect("the rule answers the shape")
        };
        // The four option sets of the rows name amd64 instruction sets alone. On arm64 they leave the
        // machine as it stands. The row of the set "avx2" above states that.
        assert_eq!(with(true, false, 8, 4), "neon3 8x4");
        assert_eq!(with(false, false, 8, 4), "neon 8x4");
        assert_eq!(with(true, true, 8, 4), "sve 8x4");
        assert_eq!(with(true, false, 15, 8), "neon3 groups 10x8+5x8");
        assert_eq!(with(true, false, 1, 1), "multiply 1x1");
    }

    /// Says that a coding below the limits of the generated kernels of upstream runs the multiply per
    /// shard that its switch leaves behind. That holds whatever the architecture, the option set or the
    /// shard size. The test covers a coding of two shards in all and a shard too small for the kernels at
    /// all.
    #[test]
    fn a_coding_below_the_limits_of_the_kernels_multiplies() {
        for arch in [Arch::Amd64, Arch::Arm64] {
            for set in ["", "gfni512", "avx512bw", "avx2", "gfni256"] {
                assert_eq!(
                    upstream_method(arch, machine(arch), set, 1, 1, 1 << 16).expect("a known set"),
                    "multiply 1x1",
                    "{set} on {}",
                    arch.name()
                );
                assert_eq!(
                    upstream_method(arch, machine(arch), set, 8, 4, CODE_GEN_MIN_SIZE - 1)
                        .expect("a known set"),
                    "multiply 8x4",
                    "a shard of {} bytes is below the kernels of {}",
                    CODE_GEN_MIN_SIZE - 1,
                    arch.name()
                );
            }
        }
    }

    /// Says that a coding whose shard is no whole count of the 64 byte passes of a generated kernel of
    /// upstream carries the marker of the multiply. That multiply codes the bytes the kernel leaves
    /// behind. A coding of whole passes carries no marker. The shard of a block of 1 MiB over 12 data
    /// shards holds 87382 bytes, which is no whole count of such a pass.
    #[test]
    fn the_bytes_a_kernel_leaves_behind_run_the_multiply_per_shard_too() {
        assert_eq!(
            upstream_method(Arch::Amd64, machine(Arch::Amd64), "", 8, 4, 87382)
                .expect("the rule answers the shape"),
            "gfni 8x4 +multiply"
        );
        assert_eq!(
            upstream_method(Arch::Amd64, machine(Arch::Amd64), "", 8, 4, 131072)
                .expect("the rule answers the shape"),
            "gfni 8x4",
            "a shard of whole passes runs no multiply beside its kernel"
        );
        assert_eq!(
            upstream_method(Arch::Arm64, machine(Arch::Arm64), "", 12, 4, 87382)
                .expect("the rule answers the shape"),
            "neon3 groups 10x4+2x4 +multiply"
        );
        assert_eq!(
            upstream_method(Arch::Arm64, machine(Arch::Arm64), "", 1, 1, 87382)
                .expect("the rule answers the shape"),
            "multiply 1x1",
            "a coding below the limits of the kernels runs that multiply over all of the shard"
        );
    }

    /// Says that an option set the tool does not know ends the rule rather than answering with the
    /// kernels of a set nobody asked for.
    #[test]
    fn an_option_set_outside_the_rows_ends_the_rule() {
        let err = upstream_method(Arch::Amd64, machine(Arch::Amd64), "sse", 8, 4, 1 << 16)
            .expect_err("no option set of the rows is named sse");
        assert!(err.contains("sse"), "{err}");
    }

    /// Says that the splitting of a coding wider than the generated kernels covers the inputs and the
    /// outputs in sets of ten. The outputs stand inside each set of inputs, as the two loops of upstream
    /// do.
    #[test]
    fn the_groups_of_a_wide_coding_split_at_ten() {
        assert_eq!(group_shapes(12, 4), "10x4+2x4");
        assert_eq!(group_shapes(15, 8), "10x8+5x8");
        assert_eq!(group_shapes(10, 10), "10x10");
        assert_eq!(group_shapes(11, 11), "10x10+10x1+1x10+1x1");
        assert_eq!(group_shapes(21, 3), "10x3+10x3+1x3");
    }

    /// Says that the grid of the tool holds the 64 shapes of a MinIO erasure set in the order of the
    /// shared benchmark file. The test also reads the shard of the block of a row, which is the block
    /// divided by the data shards and rounded up.
    #[test]
    fn the_grid_holds_the_shapes_of_a_minio_erasure_set() {
        let shapes = grid_shapes();
        assert_eq!(shapes.len(), 64);
        assert_eq!(shapes[0], (1, 1));
        assert_eq!(
            shapes[1],
            (2, 1),
            "a shape of one data shard has no shape of two parity"
        );
        assert_eq!(*shapes.last().expect("the last shape"), (15, 1));
        for (data, parity) in &shapes {
            assert!(*parity <= *data && *data + *parity <= 16, "{data}x{parity}");
        }
        assert_eq!(bench_shard_size(1), 1 << 20);
        assert_eq!(bench_shard_size(8), 131072);
        assert_eq!(bench_shard_size(15), (1 << 20) / 15 + 1);
    }

    /// Says that the rebuild cases of a shape hold the four of the shared benchmark file. The case that
    /// repeats another case of the shape is left out. The dataP of a shape of one parity shard loses the
    /// shard that its data1 loses. A case that loses two shards is no case of a shape with one parity
    /// shard.
    #[test]
    fn the_rebuild_cases_of_a_shape_leave_the_duplicates_out() {
        assert_eq!(
            grid_rebuild_cases(8, 4),
            [("data1", 1), ("dataP", 4), ("heal1", 1), ("heal2", 2)]
        );
        assert_eq!(grid_rebuild_cases(8, 1), [("data1", 1), ("heal1", 1)]);
        assert_eq!(
            grid_rebuild_cases(15, 1),
            [("data1", 1), ("heal1", 1)],
            "a shape of one parity shard rebuilds no two shards"
        );
        assert_eq!(
            grid_rebuild_cases(15, 8),
            [("data1", 1), ("dataP", 8), ("heal1", 1), ("heal2", 2)]
        );
    }

    /// Says that the name of a row of the grid states the coding that the rule reads. A name outside the
    /// grid states nothing at all. That is the case of a row of the goroutines that the tuning picks, and
    /// of a row of another benchmark.
    #[test]
    fn a_row_of_the_grid_names_the_coding_behind_it() {
        let row = rule_row("BenchmarkBlock/8x4").expect("a row of the encode");
        assert_eq!((row.set, row.coding, row.bytes), ("", Some((8, 4)), 131072));

        let row = rule_row("BenchmarkReconstruct/8x4/dataP").expect("a row of a rebuild");
        assert_eq!((row.set, row.coding), ("", Some((8, 4))));
        let row = rule_row("BenchmarkReconstruct/15x8/heal2").expect("a row of a rebuild");
        assert_eq!(row.coding, Some((15, 2)));

        let row =
            rule_row("BenchmarkISA/gfni256/reconstructdata/15x8/g1").expect("a row of a call");
        assert_eq!((row.set, row.coding), ("gfni256", Some((15, 4))));
        let row = rule_row("BenchmarkISA/avx2/split/8x4/g1").expect("a row of a split");
        assert_eq!((row.set, row.coding), ("avx2", None));

        assert!(rule_row("BenchmarkBlock/8x4-8").is_none(), "parallelism");
        assert!(
            rule_row("BenchmarkISA/gfni512/encode/8x4/auto").is_none(),
            "the rule is a rule of one goroutine"
        );
        assert!(
            rule_row("BenchmarkISA/gfni512/reconstructdata/8x1/g1").is_none(),
            "a shape of one parity shard has no row of a heal of four"
        );
        assert!(
            rule_row("BenchmarkAPI/encode").is_none(),
            "no row of the grid"
        );
        assert!(
            rule_row("BenchmarkReconstruct/8x4/nothing").is_none(),
            "no such case"
        );
    }

    /// Says that a name of either architecture reaches the rule of that architecture in either spelling,
    /// and that no other name reaches a rule at all.
    #[test]
    fn the_rule_reads_a_name_of_either_architecture() {
        assert_eq!(Arch::of_name("amd64").expect("amd64"), Arch::Amd64);
        assert_eq!(Arch::of_name("x86_64").expect("x86_64"), Arch::Amd64);
        assert_eq!(Arch::of_name(" ARM64 ").expect("arm64"), Arch::Arm64);
        let err = Arch::of_name("riscv64").expect_err("no rule of riscv");
        assert!(err.contains("riscv64"), "{err}");
    }

    /// Says that the two lines of the test of the listing reach the report: the method of a row by its
    /// name, and the tables the CPU served by theirs.
    #[test]
    fn the_lines_of_the_listing_are_read() {
        let out = format!(
            "goos: linux\n\
             {TABLE_PREFIX}neon\r\n\
             {TABLE_PREFIX}nosha3\r\n\
             {METHOD_PREFIX}BenchmarkBlock/1x1\tcopies\n\
             {METHOD_PREFIX}BenchmarkBlock/8x4\tneon table mulNeon_8x4_mlir_u1h\n\
             PASS\n"
        );
        let listing = parse_listing(&out);
        assert_eq!(listing.tables, ["neon", "nosha3"]);
        assert_eq!(listing.methods.len(), 2);
        assert_eq!(
            listing.methods["BenchmarkBlock/8x4"],
            "neon table mulNeon_8x4_mlir_u1h"
        );
        assert!(parse_listing("PASS\n").methods.is_empty());
    }

    /// Says that the machine of the rule comes out of the line that the `TestMain` of upstream prints for
    /// its own binary. The SHA3 extension of that machine comes out of the dispatch tables the binary of
    /// go/ served. That extension is gone when the run took it away with `-no-sha3`.
    #[test]
    fn the_machine_of_the_rule_comes_out_of_the_two_binaries() {
        let arm = ["neon".to_string(), "nosha3".to_string()];
        let isa = Isa::of_machine(Arch::Arm64, Some("SSE2,AVX2,SSSE3,ARM+NEON"), &arm, false)
            .expect("both binaries spoke");
        assert!(isa.neon && isa.sha3 && !isa.sve, "{isa:?}");
        assert!(
            !Isa::of_machine(Arch::Arm64, Some("SSE2,AVX2,SSSE3,ARM+NEON"), &arm, true)
                .expect("both binaries spoke")
                .sha3,
            "-no-sha3 takes the ternary XOR away from the rule beside the binaries"
        );
        // Without a line of upstream, the table of the 256-bit SVE registers names SVE by itself.
        let sve = [
            "sve256".to_string(),
            "neon".to_string(),
            "nosha3".to_string(),
        ];
        let isa = Isa::of_machine(Arch::Arm64, None, &sve, false).expect("the tables spoke");
        assert!(isa.neon && isa.sha3 && isa.sve, "{isa:?}");
        let only = ["nosha3".to_string()];
        assert!(
            !Isa::of_machine(Arch::Arm64, Some("ARM+NEON"), &only, false)
                .expect("both binaries spoke")
                .sha3,
            "a CPU without the extension serves no table with the ternary XOR"
        );
        assert!(
            Isa::of_machine(Arch::Amd64, Some("pure Go"), &[], false).is_none(),
            "a run that named no kernel of either binary names no machine"
        );
        assert!(
            Isa::of_machine(Arch::Arm64, None, &[], false).is_none(),
            "a run of upstream that printed no line and served no table names no machine"
        );
        assert_eq!(
            Isa::of_using_line("SSE2,AVX2,SSSE3,AVX512,AVX512+GFNI,AVX+GFNI").names(),
            ["AVX2", "AVX512", "AVX512+GFNI", "AVX+GFNI"]
        );
        assert_eq!(Isa::of_using_line("pure Go").names(), ["pure Go"]);
        // The tables of this package ask the CPU for the same features, so a run of upstream that
        // printed no line still names a machine.
        assert_eq!(
            Isa::of_machine(
                Arch::Amd64,
                None,
                &["gfni512".to_string(), "avx2".to_string()],
                false
            )
            .expect("the tables spoke for the machine")
            .names(),
            ["AVX2", "AVX512", "AVX512+GFNI"]
        );
    }

    /// Says that the report hands every row of the grid the cells of both trees and the quotient of their
    /// medians. The row also carries the method of go/ out of the listing and the method of upstream out
    /// of the rule.
    #[test]
    fn the_report_holds_a_row_of_each_kind() {
        let base = Tree {
            label: UPSTREAM,
            tag: String::from(UPSTREAM),
            dir: String::from(UPSTREAM),
            bin: PathBuf::from("upstream.test"),
            values: BTreeMap::from([
                (String::from("BenchmarkBlock/8x4"), vec![1000.0]),
                (String::from("BenchmarkReconstruct/8x4/data1"), vec![500.0]),
                (
                    String::from("BenchmarkISA/gfni512/split/8x4/g1"),
                    vec![900.0],
                ),
                (String::from("BenchmarkBlock/8x4_auto"), vec![1000.0]),
            ]),
            using: Some(String::from("SSE2,AVX2,SSSE3,ARM+NEON")),
        };
        let current = Tree {
            label: CURRENT_LABEL,
            tag: String::from("go"),
            dir: String::from("go"),
            bin: PathBuf::from("go.test"),
            values: BTreeMap::from([
                (String::from("BenchmarkBlock/8x4"), vec![1200.0]),
                (String::from("BenchmarkReconstruct/8x4/data1"), vec![500.0]),
                (
                    String::from("BenchmarkISA/gfni512/split/8x4/g1"),
                    vec![900.0],
                ),
                (String::from("BenchmarkBlock/8x4_auto"), vec![1000.0]),
            ]),
            using: None,
        };
        let names: Vec<String> = current.values.keys().cloned().collect();
        let listing = Listing {
            methods: BTreeMap::from([
                (
                    String::from("BenchmarkBlock/8x4"),
                    String::from("neon table mulNeon_8x4_mlir_u1h"),
                ),
                (
                    String::from("BenchmarkReconstruct/8x4/data1"),
                    String::from("neon table mulNeon_8x1_mlir_u1h"),
                ),
                (
                    String::from("BenchmarkISA/gfni512/split/8x4/g1"),
                    String::from("no coding"),
                ),
            ]),
            tables: vec![String::from("neon"), String::from("nosha3")],
        };
        let isa = Isa::of_machine(Arch::Arm64, base.using.as_deref(), &listing.tables, false)
            .expect("both binaries spoke");
        let rows = report_rows(&names, &base, &current, &listing, Arch::Arm64, isa)
            .expect("the rows of a run of the table");
        assert_eq!(
            rows[0],
            [
                "BenchmarkBlock/8x4",
                "1000.00",
                "1000.00",
                "1000.00",
                "1200.00",
                "1200.00",
                "1200.00",
                "1.200",
                "neon table mulNeon_8x4_mlir_u1h",
                "neon3 8x4",
            ]
        );
        // The names of the run reach the rows in their sorted order. That order puts the row of the
        // goroutines the tuning picks second, ahead of the two rows that the two columns read.
        assert_eq!(
            rows[1],
            [
                "BenchmarkBlock/8x4_auto",
                "1000.00",
                "1000.00",
                "1000.00",
                "1000.00",
                "1000.00",
                "1000.00",
                "1.000",
                "-",
                "-",
            ],
            "a row of goroutines that the tuning picks is no row of either column"
        );
        assert_eq!(rows[2][8], "no coding", "a Split codes nothing");
        assert_eq!(rows[2][9], "no coding");
        assert_eq!(
            rows[3][8], "neon table mulNeon_8x1_mlir_u1h",
            "the method of a rebuild row comes out of the listing"
        );
        assert_eq!(rows[3][9], "neon3 8x1", "the rebuild of one shard");
        assert_eq!(
            report_head(&base, &current).last(),
            Some(&String::from("method of upstream (by rule)"))
        );
        let doc = markdown_table(&report_head(&base, &current), &rows);
        assert!(doc.starts_with("| benchmark |"), "{doc}");
        assert_eq!(doc.matches('|').count(), (names.len() + 2) * 11);
    }

    /// Says that the lines above the report name both binaries that the two columns of methods rest on,
    /// and that a run of the grid says so.
    #[test]
    fn the_head_of_the_report_says_what_the_run_did() {
        let base = Tree {
            label: UPSTREAM,
            tag: String::from(UPSTREAM),
            dir: String::from(UPSTREAM),
            bin: PathBuf::from("upstream.test"),
            values: BTreeMap::new(),
            using: Some(String::from("SSE2,AVX2,SSSE3,ARM+NEON")),
        };
        let current = Tree {
            label: CURRENT_LABEL,
            tag: String::from("go"),
            dir: String::from("/repo/go"),
            bin: PathBuf::from("go.test"),
            values: BTreeMap::new(),
            using: None,
        };
        let listing = Listing {
            methods: BTreeMap::from([(String::from("BenchmarkBlock/1x1"), String::from("copies"))]),
            tables: vec![String::from("neon"), String::from("nosha3")],
        };
        let isa = Isa {
            avx2: false,
            avx512: false,
            gfni512: false,
            avx_gfni: false,
            neon: true,
            sve: false,
            sha3: true,
        };
        let doc = report_intro(
            &bench_cmd(true, true),
            Arch::Arm64,
            &isa,
            &base,
            &current,
            &listing,
        );
        for want in [
            "# bench: go/ against upstream",
            "Grid: on, the 64 shapes",
            "-no-sha3: on",
            "Architecture `arm64`",
            "`SSE2,AVX2,SSSE3,ARM+NEON`",
            "`ARM+NEON, SHA3`",
            "neon, nosha3",
            "method of upstream (by rule)` is no measurement",
        ] {
            assert!(
                doc.contains(want),
                "the head of the report holds no {want:?}:\n{doc}"
            );
        }
    }

    /// Says that the rule of `--print-rule` walks the rows of the grid under the names the benchmarks of
    /// the run carry. The lines of the print and the lines of the listing of the package read side by
    /// side.
    #[test]
    fn the_rows_of_the_print_are_the_rows_of_the_grid() {
        let rows = grid_rows();
        let names: Vec<&str> = rows.iter().map(|(name, _)| name.as_str()).collect();
        assert!(names.contains(&"BenchmarkBlock/1x1"));
        assert!(names.contains(&"BenchmarkReconstruct/1x1/heal1"));
        assert!(
            !names.contains(&"BenchmarkReconstruct/1x1/dataP"),
            "the duplicate case of a shape of one parity shard has no row"
        );
        assert!(names.contains(&"BenchmarkISA/avx2/encode/8x4/g1"));
        assert!(
            !names.contains(&"BenchmarkISA/avx2/reconstructdata/8x1/g1"),
            "a heal of four has no row of a shape of one parity shard"
        );
        for (name, row) in &rows {
            let read = rule_row(name).unwrap_or_else(|| panic!("the row {name} reads as nothing"));
            assert_eq!(read.set, row.set, "{name}");
            assert_eq!(read.coding, row.coding, "{name}");
            assert_eq!(read.bytes, row.bytes, "{name}");
        }
    }

    /// Says that `--print-rule` ends a run whose architecture names no dispatch table of this package.
    #[test]
    fn the_print_of_the_rule_needs_either_architecture() {
        let out = crate::cli::Out::new(crate::cli::Color::Never);
        print_rule("riscv64", &out).expect_err("no rule of riscv");
    }

    /// Checks how a run is put on one core, and that it is put nowhere without `--cpu`.
    #[test]
    fn a_pinned_run_reaches_its_core_through_the_shell_of_its_system() {
        let (name, argv) = pin_args(-1, Path::new("x.test"), &[String::from("-test.bench=.")]);
        assert_eq!(name, Path::new("x.test"));
        assert_eq!(argv.join(" "), "-test.bench=.");

        let (name, argv) = pin_args(5, Path::new("x.test"), &[String::from("-test.bench=.")]);
        let joined = format!("{} {}", name.display(), argv.join(" "));
        if cfg!(windows) {
            // start takes the affinity mask as a hexadecimal number, and an empty title keeps it from
            // taking the path of the binary for one.
            assert_eq!(
                joined,
                "cmd /c start /b /wait /affinity 20  x.test -test.bench=."
            );
        } else if cfg!(target_os = "linux") {
            assert_eq!(joined, "taskset -c 5 x.test -test.bench=.");
        }
        let (_, argv) = pin_args(5, Path::new("x.test"), &[String::from("-test.bench=.")]);
        assert_eq!(
            argv.last().expect("the arguments of the binary"),
            "-test.bench=."
        );
    }

    /// Says that the filter of a pinned Windows run cannot hold a character cmd reads as its own. The
    /// same filter is fine wherever the runs are not pinned.
    #[test]
    fn a_pinned_filter_stays_out_of_the_shell_syntax() {
        assert!(check_filter(-1, "BenchmarkGF256|Kernel").is_ok());
        assert!(check_filter(5, "BenchmarkGF256/a_0").is_ok());
        if cfg!(windows) {
            let err = check_filter(5, "A|B").expect_err("a pipe reached a shell");
            assert!(err.contains('|'), "{err}");
        }
    }

    /// Says that the columns of the table hold the median of a tree beside its smallest and largest run.
    /// A benchmark either tree did not run is a line of dashes.
    #[test]
    fn the_table_holds_the_median_of_each_tree() {
        let trees = vec![
            Tree {
                label: "base",
                tag: String::from("base"),
                dir: String::from("base"),
                bin: PathBuf::from("base.test"),
                values: BTreeMap::from([(
                    String::from("BenchmarkGF256Kernel/4x4/avo/4096"),
                    vec![9000.0, 8000.0, 8500.0],
                )]),
                using: None,
            },
            Tree {
                label: "this",
                tag: String::from("this"),
                dir: String::from("this"),
                bin: PathBuf::from("this.test"),
                values: BTreeMap::from([
                    (
                        String::from("BenchmarkGF256Kernel/4x4/avo/4096"),
                        vec![9500.0, 9600.0, 9400.0],
                    ),
                    (
                        String::from("BenchmarkGF256Kernel/4x4/mlir/4096"),
                        vec![9700.0],
                    ),
                ]),
                using: None,
            },
        ];
        let names = table_names(&trees);
        assert_eq!(
            names,
            [
                "BenchmarkGF256Kernel/4x4/avo/4096",
                "BenchmarkGF256Kernel/4x4/mlir/4096"
            ]
        );
        let head = table_head(&trees);
        let rows: Vec<Vec<String>> = names
            .iter()
            .map(|name| {
                let empty: Vec<f64> = Vec::new();
                let b = trees[0].values.get(name).unwrap_or(&empty);
                let t = trees[1].values.get(name).unwrap_or(&empty);
                let mut cells = vec![name.clone()];
                cells.extend(stat_cells(bench_stats(b)));
                cells.extend(stat_cells(bench_stats(t)));
                cells
            })
            .collect();
        assert_eq!(
            rows[0],
            [
                "BenchmarkGF256Kernel/4x4/avo/4096",
                "8500.00",
                "8000.00",
                "9000.00",
                "9500.00",
                "9400.00",
                "9600.00",
            ]
        );
        assert_eq!(
            rows[1][1..],
            ["-", "-", "-", "9700.00", "9700.00", "9700.00"]
        );
        let widths = column_widths(&head, &rows);
        assert_eq!(widths, [34, 9, 8, 8, 9, 8, 8]);
        let line = row_line(&rows[0], &widths);
        assert!(
            !line.ends_with(' '),
            "a line of the table holds no filling at its end: {line:?}"
        );
        // Every cell of a line starts at the beginning of its column, which is what makes the two
        // trees readable beside each other.
        let mut column = 0;
        for (i, cell) in rows[0].iter().enumerate() {
            assert_eq!(
                &line[column..column + cell.len()],
                cell.as_str(),
                "column {i} of {line:?}"
            );
            column += widths[i] + 2;
        }
    }

    /// Says that the head of the table names the two trees of the run. The upstream mode names the
    /// columns `upstream` and `go/`. The mode of two trees names them `base` and `this`.
    #[test]
    fn the_head_of_the_table_names_each_tree_of_the_run() {
        let upstream = vec![
            Tree::new(UPSTREAM, String::from("copy")),
            Tree::new(CURRENT_LABEL, String::from("go")),
        ];
        assert_eq!(
            table_head(&upstream),
            [
                "benchmark",
                "upstream MB/s",
                "upstream min",
                "upstream max",
                "go/ MB/s",
                "go/ min",
                "go/ max",
            ]
        );
        let trees = vec![
            Tree::new("base", String::from("base")),
            Tree::new("this", String::from("this")),
        ];
        assert_eq!(
            table_head(&trees),
            [
                "benchmark",
                "base MB/s",
                "base min",
                "base max",
                "this MB/s",
                "this min",
                "this max",
            ]
        );
    }

    /// Says that the name of the `go/` tree reaches the head of the table with its slash. That name
    /// reaches the file names of the run without the slash. The running system would take the slash for a
    /// directory.
    #[test]
    fn the_files_of_a_tree_are_named_after_its_label_without_a_separator() {
        assert_eq!(Tree::new(CURRENT_LABEL, String::new()).tag, "go");
        assert_eq!(Tree::new(UPSTREAM, String::new()).tag, UPSTREAM);
        assert_eq!(Tree::new("this", String::new()).tag, "this");
        assert_eq!(Tree::new("base", String::new()).tag, "base");
    }

    /// Says that `--base` names upstream by the word `upstream` alone, whatever case its letters are
    /// written in, and by nothing else.
    #[test]
    fn the_base_upstream_names_the_package_that_the_tool_pins() {
        assert!(is_upstream(UPSTREAM));
        assert!(is_upstream("UPSTREAM"));
        assert!(
            !is_upstream(""),
            "an empty --base names no tree and no package"
        );
        assert!(!is_upstream("../reedsolomon-base-1"));
        assert!(!is_upstream("upstream-base"));
    }

    /// Says that the upstream tree of a run is a copy of the package that `--package` names, with every
    /// benchmark file of `go/` beside the files of that package. The directory `--package` names keeps
    /// every file it had and gets no file of the run.
    #[test]
    fn the_upstream_tree_is_a_copy_with_the_benchmark_files_added() {
        let work = WorkDir::of_test();
        let source = work.dir("upstream-source");
        let nested = source.join("internal").join("gf8");
        fs::create_dir_all(&nested).expect("the directory of a run is writable");
        fs::write(
            source.join("go.mod"),
            b"module github.com/klauspost/reedsolomon\n",
        )
        .expect("the go.mod of the copy is written");
        fs::write(nested.join("mul.go"), b"package gf8\n").expect("the nested file is written");

        let cmd = BenchCmd {
            base: String::from(UPSTREAM),
            out: String::new(),
            package: source.to_string_lossy().into_owned(),
            filter: String::new(),
            count: 1,
            cpu: -1,
            tags: String::new(),
            work: String::new(),
            grid: false,
            no_sha3: false,
            report: String::new(),
            print_rule: String::new(),
        };
        let run = work.dir("bench-upstream");
        let copy = cmd
            .copy_upstream(&Out::new(Color::Never), &run)
            .expect("the copy of upstream is written");
        assert_eq!(copy, run.join(UPSTREAM), "the copy sits elsewhere");
        for name in BENCHMARK_FILES {
            let added = copy.join(name);
            assert!(added.is_file(), "the copy holds no {name}");
            assert_eq!(
                fs::read(&added).expect("the added file is readable"),
                fs::read(benchmark_file(name).expect("the repository holds its benchmark files"))
                    .expect("a benchmark file of go/ is readable"),
                "the copy holds another {name} than the one of go/"
            );
            assert!(
                !source.join(name).is_file(),
                "the run wrote into the directory that --package names"
            );
        }
        assert_eq!(
            fs::read(nested.join("mul.go")).expect("the nested file of the copy survived"),
            b"package gf8\n",
            "the copy lost a file of the package"
        );
    }
}
