//! The test command: the checks of the Go package, in the order that gives an answer soonest, and
//! stopping at the first failure.
//!
//! The steps of the command cover:
//!
//! - the formatting of the tracked Go files of the package root and of its `_gen` directory.
//! - the build of the package for both architectures.
//! - the tests of the package in the modes default, noasm and nopshufb.
//! - the check that the generated files of the package are what the lowering writes.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::cli::Out;
use crate::lower::{LowerCmd, Paths, strip_cr};
use crate::tools::split_lines;
use crate::work::WorkDir;

/// What the tool says about the step that formats the Go files of the package.
const GOFMT_NAME: &str = "gofmt of the package";

/// What the tool says about the step that compares the generated files with the lowering.
const LOWER_NAME: &str = "lower -check";

/// The architectures the package is veted for, beside the one the run sits on.
const ARCHES: [&str; 2] = ["amd64", "arm64"];

/// The tag list of each step that tests the package, in the order the command runs them. The empty
/// list is the package as it stands, built with the assembly of the machine it runs on.
const TAGS: [&str; 3] = ["", "noasm", "nopshufb"];

/// The files one run of `gofmt -l` is given at a time, which keeps the command line short.
const GOFMT_CHUNK: usize = 64;

/// The test command, run as `cargo xtask test --out <package>`.
pub(crate) struct TestCmd {
    /// The places the lowering of the last step looks in: the LLVM tools, the MLIR sources, the
    /// package and the networks of the coefficient-bit family.
    pub paths: Paths,
    /// Run the whole test suite of the package, which drops `-short` from the steps that test it.
    pub full: bool,
}

impl TestCmd {
    /// Runs every step of the package, stopping at the first that fails.
    pub(crate) fn run(&self, x: &Out) -> Result<(), String> {
        let mut paths = self.paths.clone();
        paths.resolve()?;
        let work = WorkDir::of(&paths.work)?;
        for s in steps_of(&paths, &work, self.full) {
            match s.run(x) {
                Ran::Done(line) if line.is_empty() => x.step(&s.name),
                Ran::Done(line) => x.step(&format!("{}: {}", s.name, line)),
                // The step already wrote its own status line, which the run leaves as it is.
                Ran::Announced => {}
                Ran::Failed(output, message) => {
                    x.fail(&s.display());
                    x.echo(output.as_bytes());
                    return Err(message);
                }
            }
        }
        Ok(())
    }
}

/// The steps of one run, in the order that gives an answer soonest: the formatting costs a second,
/// the tests of the package cost minutes. The step that formats writes its copies in a directory of
/// `work`.
fn steps_of(paths: &Paths, work: &WorkDir, full: bool) -> Vec<Step> {
    let package = PathBuf::from(&paths.out);
    let mut steps = vec![Step {
        name: GOFMT_NAME.to_string(),
        work: Work::GoFmt {
            dir: package.clone(),
            work: work.clone(),
        },
    }];
    for arch in ARCHES {
        steps.push(Step {
            name: format!("go vet ./... of the package for {arch}"),
            work: Work::Go {
                args: go_args(&["vet", "./..."]),
                dir: package.clone(),
                arch: Some(arch),
            },
        });
    }
    for tags in TAGS {
        let name = if tags.is_empty() {
            "go test ./... of the package".to_string()
        } else {
            format!("go test ./... of the package with {tags}")
        };
        steps.push(Step {
            name,
            work: Work::Go {
                args: test_args(full, tags),
                dir: package.clone(),
                arch: None,
            },
        });
    }
    // The check lowers with the networks committed in this repository, which the flags of the run do
    // not move.
    let mut lower = paths.clone();
    lower.nets.clear();
    steps.push(Step {
        name: LOWER_NAME.to_string(),
        work: Work::Lower { paths: lower },
    });
    steps
}

/// The program `go` and its arguments.
fn go_args(args: &[&'static str]) -> Vec<&'static str> {
    let mut out = vec!["go"];
    out.extend_from_slice(args);
    out
}

/// The arguments of the step that tests the package, with the tag list of `tags` when it is not
/// empty.
fn test_args(full: bool, tags: &'static str) -> Vec<&'static str> {
    let mut args = go_args(&["test", "-count=1"]);
    if !full {
        args.push("-short");
    }
    if !tags.is_empty() {
        args.push("-tags");
        args.push(tags);
    }
    args.push("./...");
    args
}

/// One step of the test command: what the tool says about it, and the work it does.
struct Step {
    name: String,
    work: Work,
}

/// The work of one step of the test command.
enum Work {
    /// A command of the Go tool chain: its program with its arguments, the directory it runs in, and
    /// the architecture it builds for.
    Go {
        args: Vec<&'static str>,
        dir: PathBuf,
        arch: Option<&'static str>,
    },
    /// The formatting of the Go files of the package, which reads those files and asks `gofmt` about
    /// each of them. The copies of the files go in a directory of `work`.
    GoFmt { dir: PathBuf, work: WorkDir },
    /// The check that the generated files of the package are what the lowering writes, with the
    /// places the lowering looks in.
    Lower { paths: Paths },
}

/// What a step reported.
enum Ran {
    /// The step is done and says `line` beside its name, which is empty when it wrote nothing worth
    /// keeping.
    Done(String),
    /// The step already wrote its own status line, which the run leaves as it is.
    Announced,
    /// The whole output of a step that failed, for the run to echo, with the text that ends the run.
    Failed(String, String),
}

impl Step {
    /// The line that names the step in a failure: its command line for a program, its name for
    /// anything else.
    fn display(&self) -> String {
        match &self.work {
            Work::Go { args, arch, .. } => match arch {
                Some(arch) => format!("GOARCH={arch} {}", args.join(" ")),
                None => args.join(" "),
            },
            _ => self.name.clone(),
        }
    }

    /// Runs the step.
    fn run(&self, x: &Out) -> Ran {
        match &self.work {
            Work::Go { args, dir, arch } => run_program(args, dir, *arch),
            Work::GoFmt { dir, work } => match gofmt(dir, work) {
                Ok((unformatted, total)) => {
                    if unformatted.is_empty() {
                        return Ran::Done(format!("{total} files"));
                    }
                    let count = unformatted.len();
                    Ran::Failed(
                        unformatted.join("\n"),
                        format!("{count} Go file is not gofmt'ed"),
                    )
                }
                Err((message, output)) => Ran::Failed(output, message),
            },
            Work::Lower { paths } => {
                let cmd = LowerCmd {
                    paths: paths.clone(),
                    check: true,
                    leo: false,
                };
                match cmd.run(x) {
                    Ok(()) => Ran::Announced,
                    Err(e) => Ran::Failed(String::new(), e),
                }
            }
        }
    }
}

/// Runs one program of the Go tool chain and returns the line that says the program passed. That
/// line is the last line of the output that starts with ok, and it is empty when the output holds no
/// such line.
fn run_program(args: &[&'static str], dir: &Path, arch: Option<&str>) -> Ran {
    let mut cmd = Command::new(args[0]);
    cmd.args(&args[1..])
        .current_dir(dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // The go command names the architecture it builds for in its environment alone, which leaves this
    // the one variable a step of this run has to give it.
    if let Some(arch) = arch {
        cmd.env("GOARCH", arch);
    }
    let out = match cmd.output() {
        Ok(out) => out,
        Err(e) => return Ran::Failed(String::new(), format!("{}: {e}", args.join(" "))),
    };
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    if !out.status.success() {
        return Ran::Failed(
            text,
            format!("exit status {}", out.status.code().unwrap_or(1)),
        );
    }
    Ran::Done(last_done(&text))
}

/// The last line of the output of a step that starts with ok. That is the line go test ends a package
/// with. The answer is an empty string when the step wrote no such line.
fn last_done(out: &str) -> String {
    let mut line = String::new();
    for l in split_lines(out) {
        let trimmed = l.trim();
        if trimmed.starts_with("ok") {
            line = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
        }
    }
    line
}

/// Checks the tracked Go files of the package root and of its `_gen` directory with gofmt. The answer
/// holds the files that are not formatted and the number of files the step looked at. The copies of
/// the files go in a directory of the run that this call removes again.
fn gofmt(dir: &Path, work: &WorkDir) -> Result<(Vec<String>, usize), (String, String)> {
    let run = work.dir("gofmt");
    gofmt_tree(dir, &run)
}

/// Checks the tracked files of the package in `dir` that the step covers, and returns the files
/// that are not formatted and the number of files it looked at.
///
/// gofmt reads one file per run of its standard input, so every file is copied into the directory of
/// the run first. The copy has its carriage returns taken away: a Windows checkout puts one at the
/// end of a line where gofmt wants LF. One run of the tool then reports on the whole tree.
fn gofmt_tree(dir: &Path, run: &Path) -> Result<(Vec<String>, usize), (String, String)> {
    let mut copies: Vec<(PathBuf, String)> = Vec::new();
    let mut checked = 0;
    for path in git_ls_files(dir)? {
        if !kept(&path) {
            continue;
        }
        checked += 1;
        let file = dir.join(&path);
        let text = match fs::read(&file) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // A file git still lists and the working tree no longer holds, because its removal is
                // not committed yet. Nothing of it is left to format.
                continue;
            }
            Err(e) => return Err((format!("{}: {e}", file.display()), String::new())),
        };
        let copy = run.join(&path);
        if let Some(parent) = copy.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| (format!("{}: {e}", parent.display()), String::new()))?;
        }
        fs::write(&copy, strip_cr(&text))
            .map_err(|e| (format!("{}: {e}", copy.display()), String::new()))?;
        copies.push((copy, path));
    }

    let mut unformatted: Vec<String> = Vec::new();
    for chunk in copies.chunks(GOFMT_CHUNK) {
        let out = Command::new("gofmt")
            .arg("-l")
            .args(chunk.iter().map(|(copy, _)| copy.as_path()))
            .stdin(Stdio::null())
            .output()
            .map_err(|e| (format!("gofmt: {e}"), String::new()))?;
        let listed = String::from_utf8_lossy(&out.stdout);
        let errors = String::from_utf8_lossy(&out.stderr);
        let mut named = 0;
        for line in split_lines(&listed) {
            if let Some((_, path)) = chunk.iter().find(|(copy, _)| copy == Path::new(line)) {
                named += 1;
                unformatted.push(path.clone());
            }
        }
        for line in split_lines(&errors) {
            if let Some((copy, path)) = chunk.iter().find(|(copy, _)| reports(copy, line)) {
                named += 1;
                unformatted.push(format!(
                    "{path}: {}",
                    &line[copy.as_os_str().to_string_lossy().len() + 1..]
                ));
            }
        }
        if !out.status.success() && named == 0 {
            // None of the lines gofmt wrote named one of the files it was given, so the run itself
            // went wrong. The line that ends the run says the exit code, the way a step that runs a
            // program of the Go tool chain says it. The echo carries what gofmt complained about.
            let code = out.status.code().unwrap_or(1);
            return Err((format!("gofmt: exit status {code}"), errors.into_owned()));
        }
    }
    Ok((unformatted, checked))
}

/// Reports whether `path`, a tracked file of the package, is one the formatting step covers: a Go
/// file of the root of the package or of its `_gen` directory.
fn kept(path: &str) -> bool {
    path.ends_with(".go") && (!path.contains('/') || path.starts_with("_gen/"))
}

/// Reports whether `line`, a line gofmt wrote to its standard error, is the complaint of `copy`. That
/// line names the file it could not read ahead of the position and the message.
fn reports(copy: &Path, line: &str) -> bool {
    let name = copy.as_os_str().to_string_lossy();
    match line.strip_prefix(&*name) {
        Some(rest) => rest.starts_with(':'),
        None => false,
    }
}

/// The tracked files of the repository in `dir`, named as git names them: with a slash between the
/// directories.
fn git_ls_files(dir: &Path) -> Result<Vec<String>, (String, String)> {
    let out = Command::new("git")
        .arg("ls-files")
        .arg("-z")
        .current_dir(dir)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| (format!("git: {e}"), String::new()))?;
    if !out.status.success() {
        // The text of the run is what git complained about. The line that ends the run leaves that
        // text for the echo, the way a step that runs a program leaves its output.
        let code = out.status.code().unwrap_or(1);
        return Err((
            format!("git ls-files in {}: exit status {code}", dir.display()),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ));
    }
    let names = String::from_utf8_lossy(&out.stdout);
    Ok(names
        .split('\0')
        .filter(|name| !name.is_empty())
        .map(|name| name.to_string())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Says that the arguments of a step of the package name the go command first, and that the
    /// architecture of a vet step stands outside them.
    #[test]
    fn a_vet_step_names_the_architecture_outside_its_arguments() {
        let paths = Paths {
            llvm: String::new(),
            mlir: String::new(),
            out: "C:/Temp/reedsolomon-gf256/pkg".to_string(),
            nets: String::new(),
            work: String::new(),
            rust: String::new(),
        };
        let steps = steps_of(&paths, &WorkDir::of_test(), false);
        let names: Vec<&str> = steps.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "gofmt of the package",
                "go vet ./... of the package for amd64",
                "go vet ./... of the package for arm64",
                "go test ./... of the package",
                "go test ./... of the package with noasm",
                "go test ./... of the package with nopshufb",
                "lower -check",
            ],
            "{names:?}"
        );

        let vet = &steps[2];
        assert_eq!(vet.display(), "GOARCH=arm64 go vet ./...");
        match &vet.work {
            Work::Go { args, dir, arch } => {
                assert_eq!(args, &["go", "vet", "./..."]);
                assert_eq!(arch, &Some("arm64"));
                assert_eq!(dir, &PathBuf::from(paths.out.as_str()));
            }
            _ => panic!("the arm64 vet step runs no program"),
        }

        // The failure of a step that runs no program is named by what the step is.
        assert_eq!(steps[0].display(), "gofmt of the package");
    }

    /// Says which flags the steps that test the package carry, with `-short` only when the run is not
    /// the whole suite.
    #[test]
    fn the_test_steps_hold_short_unless_the_run_is_full() {
        assert_eq!(
            test_args(false, ""),
            ["go", "test", "-count=1", "-short", "./..."]
        );
        assert_eq!(test_args(true, ""), ["go", "test", "-count=1", "./..."]);
        assert_eq!(
            test_args(false, "nopshufb"),
            [
                "go", "test", "-count=1", "-short", "-tags", "nopshufb", "./..."
            ]
        );
    }

    /// Keeps the line go test ends a package with, the whitespace of it collapsed, out of the noise a
    /// run writes around it.
    #[test]
    fn the_line_that_says_a_package_passed_is_the_last_ok_line() {
        let out = "goos: windows\n\
                   pkg: github.com/klauspost/reedsolomon\n\
                   --- FAIL: TestFoo (0.00s)\n\
                   ok  \tgithub.com/klauspost/reedsolomon\t123.872s\n\
                   ok  \tgithub.com/klauspost/reedsolomon/benchmark\t0.500s\n";
        assert_eq!(
            last_done(out),
            "ok github.com/klauspost/reedsolomon/benchmark 0.500s"
        );
        assert_eq!(last_done("no ok line here\n"), "");
        assert_eq!(last_done(""), "");
    }

    /// Names the files of the package the formatting step covers: the Go files of the package root
    /// and of its `_gen` directory.
    #[test]
    fn the_formatting_step_covers_the_package_root_and_gen() {
        for path in ["galois.go", "_gen/gen.go", "_gen/sub/deep.go"] {
            assert!(kept(path), "{path}");
        }
        for path in [
            "galois.rs",
            "benchmark/run.go",
            "examples/main.go",
            "gen/go.go",
        ] {
            assert!(!kept(path), "{path}");
        }
    }

    /// Says that the complaint of gofmt about a file is attributed to that file, and that a file whose
    /// name only starts with it is not.
    #[test]
    fn a_complaint_of_gofmt_names_its_file() {
        let copy = Path::new("tmp/galois.go");
        assert!(reports(copy, "tmp/galois.go:3:5: expected 'package'"));
        assert!(!reports(copy, "tmp/galois.go2:3:5: expected 'package'"));
        assert!(!reports(copy, "tmp/other.go:3:5: expected 'package'"));
    }
}
