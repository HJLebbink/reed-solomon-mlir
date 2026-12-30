//! The command `bench`: two trees of the Go package timed in turn, so that a drift of the machine hits both.
//!
//! Each tree gets one test binary. The table shows the median of the runs of a benchmark beside its slowest and its
//! fastest run. docs/xtask.md describes the flags.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::LazyLock;

use regex::Regex;

use crate::cli::Out;
use crate::tools::output;
use crate::upstream::Source;
use crate::work::{RunDir, package_dir};

/// The benchmark files of `go/` that join the copy of upstream. They call only the API that both packages share.
const BENCHMARK_FILES: [&str; 3] = [
    "go/block_test.go",
    "go/api_bench_test.go",
    "go/isa_bench_test.go",
];

/// The command `bench`.
#[derive(clap::Args)]
pub(crate) struct BenchCmd {
    /// The tree to time against, or `upstream` for the pinned commit of upstream
    #[arg(long, value_name = "DIR")]
    base: String,
    /// The Go package to time [default: go/ of this repository]
    #[arg(long, value_name = "DIR")]
    out: Option<PathBuf>,
    #[command(flatten)]
    source: Source,
    /// The benchmarks to run, as -test.bench takes them
    #[arg(long, value_name = "REGEXP", default_value = "BenchmarkBlock")]
    filter: String,
    /// The runs of each tree
    #[arg(long, value_name = "N", default_value_t = 5, value_parser = clap::value_parser!(u32).range(1..))]
    count: u32,
    /// The core that every run is pinned to [default: no pinning]
    #[arg(long, value_name = "N")]
    cpu: Option<u32>,
    /// The build tags of both trees
    #[arg(long, value_name = "LIST", default_value = "")]
    tags: String,
    /// Walk the 64 shapes of a MinIO erasure set
    #[arg(long)]
    grid: bool,
    /// The directory a run writes its files into and removes them from [default: rust/target/xtask]
    #[arg(long, value_name = "DIR")]
    work: Option<PathBuf>,
}

/// One of the two trees.
struct Tree {
    /// The name of its columns in the table.
    label: &'static str,
    dir: PathBuf,
    binary: PathBuf,
    /// The MB/s of every run, by the name of the benchmark.
    values: BTreeMap<String, Vec<f64>>,
}

impl BenchCmd {
    pub(crate) fn run(&self, x: &Out) -> Result<(), String> {
        check_filter(self.cpu, &self.filter)?;
        let go = package_dir(self.out.as_deref())?;
        let work = RunDir::new(self.work.as_deref(), "bench")?;
        let dirs = if self.base.eq_ignore_ascii_case("upstream") {
            let copy = work.join("upstream");
            self.source.copy(&copy, &BENCHMARK_FILES)?;
            [("upstream", copy), ("go/", go)]
        } else {
            [
                ("base", package_dir(Some(Path::new(&self.base)))?),
                ("this", go),
            ]
        };
        let mut trees = Vec::new();
        for (label, dir) in dirs {
            let binary = work.join(format!("{}.test.exe", label.trim_end_matches('/')));
            let to = binary.to_string_lossy();
            output(
                "go",
                &["test", "-c", "-o", &to, "-tags", &self.tags, "."],
                &dir,
            )?;
            x.step(&format!(
                "built the test binary of {label}: {}",
                dir.display()
            ));
            trees.push(Tree {
                label,
                dir,
                binary,
                values: BTreeMap::new(),
            });
        }
        for run in 1..=self.count {
            for tree in &mut trees {
                let found = self.time(tree, &work.join("run.out"))?;
                x.step(&format!(
                    "run {run} of {}: {}: {found} benchmarks",
                    self.count, tree.label
                ));
            }
        }
        print_table(x, &trees);
        Ok(())
    }

    /// Runs the binary of a tree once and returns the count of benchmarks in its output.
    fn time(&self, tree: &mut Tree, log: &Path) -> Result<usize, String> {
        let (program, args) = pinned(self.cpu, &tree.binary, &self.run_args());
        // A pinned run on Windows reaches the binary through cmd, which hands a file on and not a pipe.
        let failed = |e: std::io::Error| format!("{}: {e}", tree.binary.display());
        let file = fs::File::create(log).map_err(failed)?;
        let status = Command::new(program)
            .args(args)
            .current_dir(&tree.dir)
            .stdout(file.try_clone().map_err(failed)?)
            .stderr(file)
            .status()
            .map_err(failed)?;
        let text = fs::read_to_string(log).map_err(failed)?;
        let runs = parse_bench_output(&text);
        if !status.success() {
            return Err(format!("{}: {status}\n{text}", tree.binary.display()));
        }
        if runs.is_empty() {
            let (label, filter) = (tree.label, &self.filter);
            return Err(format!("no benchmark of {label} matches {filter:?}"));
        }
        let found = runs.len();
        for (name, mbps) in runs {
            tree.values.entry(name).or_default().push(mbps);
        }
        Ok(found)
    }

    fn run_args(&self) -> Vec<String> {
        // The name matches no test, and it holds no character that cmd would read as its own.
        let mut args = vec![
            "-test.run=no_test".to_string(),
            format!("-test.bench={}", self.filter),
            "-test.count=1".to_string(),
        ];
        // The flag lives in go/block_test.go, which both trees hold.
        args.extend(self.grid.then(|| "-grid".to_string()));
        args
    }
}

/// The program and the arguments that run `binary` on the core `cpu`.
fn pinned(cpu: Option<u32>, binary: &Path, args: &[String]) -> (PathBuf, Vec<String>) {
    let Some(cpu) = cpu else {
        return (binary.to_path_buf(), args.to_vec());
    };
    let binary = binary.to_string_lossy().into_owned();
    let mut words: Vec<String>;
    let program = if cfg!(windows) {
        let mask = format!("{:x}", 1u64.checked_shl(cpu).unwrap_or(0));
        // The empty word is the title of the window. Without it, start takes the binary for the title.
        words = [
            "/c",
            "start",
            "/b",
            "/wait",
            "/affinity",
            &mask,
            "",
            &binary,
        ]
        .map(String::from)
        .to_vec();
        "cmd"
    } else {
        words = ["-c", &cpu.to_string(), &binary].map(String::from).to_vec();
        "taskset"
    };
    words.extend_from_slice(args);
    (program.into(), words)
}

/// Fails when a pinned run on Windows would hand cmd a character of its own syntax.
fn check_filter(cpu: Option<u32>, filter: &str) -> Result<(), String> {
    if cfg!(windows) && cpu.is_some() && filter.contains(['&', '|', '<', '>', '^', '(']) {
        return Err(format!(
            "cmd reads a character of the filter {filter:?} as its own: run without --cpu, or keep the filter to \
             letters, digits, /, . and _"
        ));
    }
    Ok(())
}

/// The count of goroutines that go test puts behind the name of a benchmark.
static GOROUTINES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"-\d+$").unwrap());

/// The name and the MB/s of every benchmark in the output of a test binary. A benchmark without MB/s is left out. A
/// line looks like this:
///
/// ```text
/// BenchmarkBlock/12x4-8    573148    1802 ns/op    8934.55 MB/s    0 B/op    0 allocs/op
/// ```
pub(crate) fn parse_bench_output(text: &str) -> Vec<(String, f64)> {
    let run = |line: &str| {
        let words: Vec<&str> = line.split_whitespace().collect();
        let at = words.iter().position(|w| *w == "MB/s")?;
        let mbps = words.get(at.checked_sub(1)?)?.parse().ok()?;
        let name = words[0].starts_with("Benchmark").then_some(words[0])?;
        Some((GOROUTINES.replace(name, "").into_owned(), mbps))
    };
    text.lines().filter_map(run).collect()
}

/// The median, the smallest and the largest of the MB/s of some runs.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Stats {
    pub median: f64,
    pub min: f64,
    pub max: f64,
}

/// The statistics of some runs, or `None` without a run.
pub(crate) fn stats(values: &[f64]) -> Option<Stats> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    let upper = *sorted.get(mid)?;
    Some(Stats {
        median: match sorted.len() % 2 {
            1 => upper,
            _ => (sorted[mid - 1] + upper) / 2.0,
        },
        min: sorted[0],
        max: sorted[sorted.len() - 1],
    })
}

/// The three cells of a table for some runs, with dashes where there is none.
pub(crate) fn cells(stats: Option<Stats>) -> [String; 3] {
    let text = |value: fn(Stats) -> f64| stats.map_or("-".into(), |s| format!("{:.2}", value(s)));
    [text(|s| s.median), text(|s| s.min), text(|s| s.max)]
}

fn print_table(x: &Out, trees: &[Tree]) {
    let mut names: Vec<&String> = trees.iter().flat_map(|t| t.values.keys()).collect();
    names.sort();
    names.dedup();
    let mut head = vec!["benchmark".to_string()];
    for t in trees {
        head.extend(["MB/s", "min", "max"].map(|column| format!("{} {column}", t.label)));
    }
    let mut rows = vec![head];
    for name in names {
        let mut row = vec![name.clone()];
        for t in trees {
            row.extend(cells(t.values.get(name).and_then(|v| stats(v))));
        }
        rows.push(row);
    }
    print_rows(x, &rows);
}

/// Writes the rows of a table, with every cell as wide as its column.
pub(crate) fn print_rows(x: &Out, rows: &[Vec<String>]) {
    let count = rows.first().map_or(0, Vec::len);
    let width = |at: usize| {
        rows.iter()
            .map(|r| r[at].chars().count())
            .max()
            .unwrap_or(0)
    };
    let widths: Vec<usize> = (0..count).map(width).collect();
    x.plain("");
    for row in rows {
        let cells = row
            .iter()
            .zip(&widths)
            .map(|(cell, width)| format!("{cell:width$}"));
        x.plain(cells.collect::<Vec<_>>().join("  ").trim_end());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_output_of_a_run_gives_the_name_and_the_speed_of_each_benchmark() {
        let text = "goos: windows\r\n\
                    BenchmarkBlock/8x4-12  \t  573148\t   1802 ns/op\t8934.55 MB/s\t       0 B/op\r\n\
                    BenchmarkWithoutBytes-12\t 1000000\t   100.5 ns/op\r\n\
                    --- SKIP: BenchmarkSkipped-12 (0.00s)\r\nPASS\r\n";
        assert_eq!(
            parse_bench_output(text),
            [("BenchmarkBlock/8x4".to_string(), 8934.55)]
        );
    }

    #[test]
    fn the_median_of_an_even_count_is_the_mean_of_the_middle_two() {
        let of = |values: &[f64]| stats(values).map(|s| (s.median, s.min, s.max));
        assert_eq!(of(&[9.0, 8.0, 8.5]), Some((8.5, 8.0, 9.0)));
        assert_eq!(of(&[10.0, 8.0, 9.0, 8.0]), Some((8.5, 8.0, 10.0)));
        assert_eq!(of(&[]), None);
        assert_eq!(cells(None), ["-", "-", "-"]);
    }

    #[test]
    fn a_pinned_run_goes_through_the_program_that_pins() {
        let args = ["-test.bench=.".to_string()];
        let (program, words) = pinned(None, Path::new("x.test"), &args);
        assert_eq!((program, words), (PathBuf::from("x.test"), args.to_vec()));
        let (program, words) = pinned(Some(5), Path::new("x.test"), &args);
        let line = format!("{} {}", program.display(), words.join(" "));
        match cfg!(windows) {
            true => assert_eq!(
                line,
                "cmd /c start /b /wait /affinity 20  x.test -test.bench=."
            ),
            false => assert_eq!(line, "taskset -c 5 x.test -test.bench=."),
        }
        assert!(check_filter(None, "A|B").is_ok());
        assert_eq!(check_filter(Some(5), "A|B").is_err(), cfg!(windows));
    }
}
