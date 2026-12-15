//! The work directory the files of a run are written into.
//!
//! A command writes the files of its steps into a subdirectory of one work directory and removes that
//! subdirectory again, whether the run finished or failed part way. The flag `--work` names the work
//! directory. Left alone it is the directory `target/xtask` under the workspace, which is the `rust`
//! directory of this repository. A test takes `target/xtask-test` beside it, so that the files of a
//! test never sit among the files of a command.

use std::fs;
use std::path::{Path, PathBuf};

use crate::lower::tool_root;

/// The directory under the workspace that holds the work directories of a command. The workspace is
/// the `rust` directory of this repository, which is where cargo runs.
const WORK_DIR: &str = "rust/target/xtask";

/// The directory under the workspace that holds the work directories of a test.
#[cfg(test)]
const TEST_DIR: &str = "rust/target/xtask-test";

/// The work directory of a run: the directory its subdirectories are made in.
#[derive(Clone)]
pub(crate) struct WorkDir {
    root: PathBuf,
}

impl WorkDir {
    /// The work directory of a command: the directory `--work` names, or `target/xtask` under the
    /// workspace when the flag names none. The directory is made when it is missing.
    pub(crate) fn of(flag: &str) -> Result<Self, String> {
        let root = if flag.is_empty() {
            tool_root()?.join(WORK_DIR)
        } else {
            PathBuf::from(flag)
        };
        Self::made(root)
    }

    /// The work directory of a test: `target/xtask-test` under the workspace.
    #[cfg(test)]
    pub(crate) fn of_test() -> Self {
        let root = tool_root()
            .expect("a test runs in a directory under the root of the repository")
            .join(TEST_DIR);
        Self::made(root).expect("the work directory of a test is writable")
    }

    /// The work directory `root`, made when it is missing.
    fn made(root: PathBuf) -> Result<Self, String> {
        fs::create_dir_all(&root).map_err(|e| format!("{}: {e}", root.display()))?;
        Ok(Self { root })
    }

    /// The directory of one run, named for `tag` and ready to write. It goes away with the value that
    /// holds it, so a run leaves nothing behind of its own.
    pub(crate) fn dir(&self, tag: &str) -> RunDir {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("a clock after 1970")
            .as_nanos();
        let dir = self
            .root
            .join(format!("xtask-{tag}-{}-{unique}", std::process::id()));
        fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        RunDir(dir)
    }

    /// The directory itself.
    #[cfg(test)]
    pub(crate) fn root(&self) -> &Path {
        &self.root
    }
}

/// The directory one run writes the files of its steps into.
pub(crate) struct RunDir(PathBuf);

impl std::ops::Deref for RunDir {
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

    /// Says that two runs of one tag get directories of their own.
    ///
    /// - A run removes the directory it made.
    /// - A run of a `--work` directory writes where the flag named it.
    #[test]
    fn a_run_gets_a_directory_of_its_own() {
        let work = WorkDir::of("").expect("the default work directory is writable");
        assert!(
            work.root().ends_with(WORK_DIR),
            "the default work directory is {} under the workspace, not {}",
            WORK_DIR,
            work.root().display()
        );
        let one = work.dir("check");
        let two = work.dir("check");
        assert_ne!(
            one.to_path_buf(),
            two.to_path_buf(),
            "two runs share one directory"
        );
        let marker = one.join("kept");
        fs::write(&marker, b"run").expect("the directory of a run is writable");
        let first = one.to_path_buf();
        drop(one);
        assert!(!first.exists(), "the run left its directory behind");
        let second = two.to_path_buf();
        drop(two);
        assert!(!second.exists(), "the second run left its directory behind");

        // A run of a command that was given --work writes where the flag named it. The directory of
        // the flag is made of its own and goes away again with the test.
        let named = WorkDir::of_test().root().join("named-by-the-flag");
        let of_flag =
            WorkDir::of(&named.to_string_lossy()).expect("the --work directory is writable");
        assert_eq!(
            of_flag.root(),
            named.as_path(),
            "the flag named the directory"
        );
        let run = of_flag.dir("lower");
        assert!(
            run.starts_with(&named),
            "the run of a --work directory wrote outside it: {}",
            run.display()
        );
        drop(run);
        let _ = fs::remove_dir_all(&named);
    }
}
