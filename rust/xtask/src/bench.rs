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

/// The flag of a test binary that walks the shapes of the grid.
const GRID_FLAG: &str = "-grid";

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
        let upstream = is_upstream(&self.base);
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

    /// The arguments of one run of a test binary: the benchmarks of the filter, and `-grid` in the grid
    /// mode. Both trees get the same arguments, so the two walk the same rows under the same names.
    fn run_args(&self) -> Vec<String> {
        let mut args = bench_args(&self.filter);
        if self.grid {
            args.push(GRID_FLAG.to_string());
        }
        args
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
    fn bench_cmd(grid: bool) -> BenchCmd {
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
        }
    }

    /// Says that the flag of the grid mode stands behind the arguments of the filter, and that a run
    /// without the mode has no such flag.
    #[test]
    fn the_grid_flag_joins_the_arguments_of_a_run() {
        assert_eq!(
            bench_cmd(false).run_args().join(" "),
            "-test.run=xtask_no_test -test.bench=BenchmarkBlock -test.count=1"
        );
        assert_eq!(
            bench_cmd(true).run_args().join(" "),
            "-test.run=xtask_no_test -test.bench=BenchmarkBlock -test.count=1 -grid"
        );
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
