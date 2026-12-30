//! Upstream, the Go package github.com/klauspost/reedsolomon at one pinned commit, and the command `vectors` that
//! runs it.

use std::fs;
use std::path::{Path, PathBuf};

use crate::cli::Out;
use crate::tools::{output, run};
use crate::work::{RunDir, package_dir, repository};

/// The commit whose answers the vector file holds, and which `bench --base upstream` times.
const UPSTREAM: &str = "github.com/klauspost/reedsolomon@f7c17fae6f4eee98b2f79b5c08f17348b2a3aec6";

/// The vector file and the Go test that writes it.
const VECTORS: &str = "rust/reedsolomon/testdata/vectors.bin";
const WRITER: &str = "rust/reedsolomon/testdata/rs_vectors_test.go";

/// The flag of the commands that copy upstream.
#[derive(clap::Args, Default)]
pub(crate) struct Source {
    /// A local copy of upstream at the pinned commit [default: the go command downloads it]
    #[arg(long, value_name = "DIR")]
    pub package: Option<PathBuf>,
}

impl Source {
    /// Copies upstream into the new directory `to` and adds files of this repository to the copy.
    pub(crate) fn copy(&self, to: &Path, added: &[&str]) -> Result<(), String> {
        let from = match &self.package {
            Some(dir) => package_dir(Some(dir))?,
            None => {
                output("go", &["mod", "download", UPSTREAM], repository())?;
                let list = ["list", "-m", "-f", "{{.Dir}}", UPSTREAM];
                output("go", &list, repository())?.trim().into()
            }
        };
        copy_dir(&from, to)?;
        for file in added {
            let name = Path::new(file).file_name().expect("the path of a file");
            copy_file(&repository().join(file), &to.join(name))?;
        }
        Ok(())
    }
}

fn copy_dir(from: &Path, to: &Path) -> Result<(), String> {
    let failed = |e: std::io::Error| format!("{}: {e}", from.display());
    fs::create_dir_all(to).map_err(failed)?;
    for entry in fs::read_dir(from).map_err(failed)? {
        let path = entry.map_err(failed)?.path();
        let to = to.join(path.file_name().expect("an entry has a name"));
        match path.is_dir() {
            true => copy_dir(&path, &to)?,
            false => copy_file(&path, &to)?,
        }
    }
    Ok(())
}

/// Writes a new file with the bytes of another. `fs::copy` would also copy the read-only mode of a downloaded file.
fn copy_file(from: &Path, to: &Path) -> Result<(), String> {
    let copied = fs::read(from).and_then(|bytes| fs::write(to, bytes));
    copied.map_err(|e| format!("{} to {}: {e}", from.display(), to.display()))
}

/// The command `vectors`.
#[derive(clap::Args)]
pub(crate) struct VectorsCmd {
    #[command(flatten)]
    source: Source,
    /// The directory a run writes its files into and removes them from [default: rust/target/xtask]
    #[arg(long, value_name = "DIR")]
    work: Option<PathBuf>,
}

impl VectorsCmd {
    pub(crate) fn run(&self, x: &Out) -> Result<(), String> {
        let dir = RunDir::new(self.work.as_deref(), "vectors")?;
        let copy = dir.join("upstream");
        self.source.copy(&copy, &[WRITER])?;
        let file = repository().join(VECTORS);
        let flag = format!("-rs-vectors={}", file.display());
        let args = [
            "test",
            "-run",
            "TestWriteRSVectors",
            "-count=1",
            ".",
            "-args",
            &flag,
        ];
        run("go", &args, &copy)?;
        x.step(&format!("wrote {}", file.display()));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The go command keeps its downloads read only, and the added files must go into the copy.
    #[test]
    fn the_copy_holds_writable_files_and_leaves_the_source_alone() {
        let dir = RunDir::of_test("upstream");
        let from = dir.join("from");
        fs::create_dir_all(from.join("inner")).unwrap();
        fs::write(
            from.join("go.mod"),
            "module github.com/klauspost/reedsolomon\n",
        )
        .unwrap();
        let inner = from.join("inner/mul.go");
        fs::write(&inner, "package inner\n").unwrap();
        let mut mode = fs::metadata(&inner).unwrap().permissions();
        mode.set_readonly(true);
        fs::set_permissions(&inner, mode.clone()).unwrap();

        let source = Source {
            package: Some(from.clone()),
        };
        let copy = dir.join("copy");
        source.copy(&copy, &[WRITER]).unwrap();
        fs::write(copy.join("inner/mul.go"), "changed").unwrap();
        assert!(copy.join("rs_vectors_test.go").is_file());
        assert_eq!(fs::read_dir(&from).unwrap().count(), 2);

        #[allow(clippy::permissions_set_readonly_false)]
        mode.set_readonly(false);
        fs::set_permissions(&inner, mode).unwrap();
    }
}
