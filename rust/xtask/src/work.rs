//! The directories that a command reads and writes.

use std::fs;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// The root of this repository, which cargo fixes when it builds the tool.
pub(crate) fn repository() -> &'static Path {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2);
    root.expect("the tool stands in rust/xtask")
}

/// The Go package that `--out` names, or the one of this repository.
pub(crate) fn package_dir(out: Option<&Path>) -> Result<PathBuf, String> {
    let dir = out.map_or_else(|| repository().join("go"), Path::to_path_buf);
    let module = fs::read_to_string(dir.join("go.mod")).unwrap_or_default();
    match module.lines().next() {
        Some("module github.com/klauspost/reedsolomon") => Ok(dir),
        _ => Err(format!("{} holds no go.mod of reedsolomon", dir.display())),
    }
}

/// A directory of one run, which goes away with the value.
pub(crate) struct RunDir(PathBuf);

impl RunDir {
    /// Makes a directory for `tag` inside `work`, which is `rust/target/xtask` when no flag names one.
    pub(crate) fn new(work: Option<&Path>, tag: &str) -> Result<RunDir, String> {
        let work = work.map_or_else(|| repository().join("rust/target/xtask"), Path::to_path_buf);
        let since = SystemTime::now().duration_since(UNIX_EPOCH);
        let nanos = since.expect("a clock after 1970").as_nanos();
        let name = format!("{tag}-{}-{nanos}", std::process::id());
        // The programs that write into the directory run in other directories, so its path is absolute.
        let dir = std::path::absolute(work.join(name)).map_err(|e| e.to_string())?;
        fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        Ok(RunDir(dir))
    }

    #[cfg(test)]
    pub(crate) fn of_test(tag: &str) -> RunDir {
        RunDir::new(Some(&repository().join("rust/target/xtask-test")), tag).unwrap()
    }
}

impl Deref for RunDir {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for RunDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_gets_a_directory_of_its_own_and_removes_it() {
        let work = RunDir::of_test("work");
        let (one, two) = (
            RunDir::new(Some(&work), "run").unwrap(),
            RunDir::new(Some(&work), "run").unwrap(),
        );
        assert_ne!(*one, *two);
        fs::write(one.join("file"), "text").unwrap();
        let path = one.to_path_buf();
        assert!(path.starts_with(&*work) && path.is_absolute());
        drop(one);
        assert!(!path.exists() && two.exists());
    }

    #[test]
    fn a_package_is_known_by_its_module() {
        assert!(package_dir(None).is_ok());
        let dir = RunDir::of_test("package");
        assert!(package_dir(Some(&dir)).is_err());
        fs::write(dir.join("go.mod"), "module example.com/other\n").unwrap();
        assert!(package_dir(Some(&dir)).is_err());
    }
}
