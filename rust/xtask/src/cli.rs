//! What a command writes to the terminal: green for a step that is done, red for a failure.

use std::io::{IsTerminal, Write};

use clap::ColorChoice;

/// The output of one run. The flag `--color` alone decides whether it holds colors.
pub(crate) struct Out {
    color: bool,
}

impl Out {
    pub(crate) fn new(choice: ColorChoice) -> Self {
        let color = match choice {
            ColorChoice::Always => true,
            ColorChoice::Never => false,
            ColorChoice::Auto => std::io::stdout().is_terminal(),
        };
        Self { color }
    }

    fn paint(&self, code: &str, text: &str) -> String {
        match self.color {
            true => format!("\x1b[{code}m{text}\x1b[0m"),
            false => text.to_string(),
        }
    }

    pub(crate) fn green(&self, text: &str) -> String {
        self.paint("1;32", text)
    }

    pub(crate) fn yellow(&self, text: &str) -> String {
        self.paint("33", text)
    }

    /// Reports a step that is done.
    pub(crate) fn step(&self, text: &str) {
        self.plain(&format!("ok   {}", self.green(text)));
    }

    /// Reports a failure on the standard error.
    pub(crate) fn fail(&self, text: &str) {
        eprintln!("FAIL {}", self.paint("1;31", text));
    }

    /// Writes one line. A reader that closed the pipe, such as `head`, does not stop the command.
    pub(crate) fn plain(&self, text: &str) {
        let _ = writeln!(std::io::stdout(), "{text}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flag_alone_decides_the_colors() {
        let green = |choice| Out::new(choice).green("done");
        assert_eq!(green(ColorChoice::Always), "\x1b[1;32mdone\x1b[0m");
        assert_eq!(green(ColorChoice::Never), "done");
    }
}
