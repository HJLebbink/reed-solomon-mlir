//! The command `test`: the checks of the Rust workspace, or those of a Go package. docs/testing.md lists them.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::cli::Out;
use crate::lower::{LowerCmd, Places};
use crate::tools::{output, output_of, run};
use crate::work::{package_dir, repository};

/// The command `test`.
#[derive(clap::Args)]
pub(crate) struct TestCmd {
    /// Check the Go package in this directory [default: check the Rust workspace]
    #[arg(long, value_name = "DIR")]
    out: Option<PathBuf>,
    /// Run the whole Go test suite instead of the short one
    #[arg(long, requires = "out")]
    full: bool,
    #[command(flatten)]
    places: Places,
}

impl TestCmd {
    /// Runs the checks and stops at the first that fails.
    pub(crate) fn run(self, x: &Out) -> Result<(), String> {
        let Some(out) = &self.out else {
            let workspace = repository().join("rust");
            run("cargo", &["fmt", "--check", "--all"], &workspace)?;
            let clippy = ["clippy", "--all-targets", "--", "-D", "warnings"];
            run("cargo", &clippy, &workspace)?;
            return run("cargo", &["test", "--workspace"], &workspace);
        };
        let go = package_dir(Some(out))?;
        let unformatted = output("gofmt", &["-l", "."], &go)?;
        if !unformatted.is_empty() {
            return Err(format!("gofmt would change these files:\n{unformatted}"));
        }
        for arch in ["amd64", "arm64"] {
            output_of(
                Command::new("go")
                    .args(["vet", "./..."])
                    .env("GOARCH", arch),
                &go,
            )?;
            same_files(arch, &go)?;
        }
        x.step("gofmt, go vet and the files of the build tags");
        for tags in ["", "noasm"] {
            let mut args = vec!["test", "-count=1", "-tags", tags, "./..."];
            if !self.full {
                args.insert(2, "-short");
            }
            run("go", &args, &go)?;
        }
        let lower = LowerCmd {
            check: true,
            out: self.out,
            places: self.places,
        };
        lower.run(x)
    }
}

/// Fails when the tags `noasm` and `nopshufb` select different files. The tests run under `noasm` alone, and that run
/// stands for both tags while they build the same package.
fn same_files(arch: &str, go: &Path) -> Result<(), String> {
    let files = |tag| {
        let format = "{{.GoFiles}} {{.SFiles}} {{.TestGoFiles}} {{.XTestGoFiles}}";
        let args = ["list", "-tags", tag, "-f", format, "./..."];
        output_of(Command::new("go").args(args).env("GOARCH", arch), go)
    };
    match files("noasm")? == files("nopshufb")? {
        true => Ok(()),
        false => Err(format!(
            "the tags noasm and nopshufb build other files on {arch}"
        )),
    }
}
