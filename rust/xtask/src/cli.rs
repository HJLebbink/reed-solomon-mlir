//! The output of the command line: what a step reported, in the colors clap uses for them.
//!
//! Green marks a step that is done, cyan names what another command carries, and red a failure. The
//! flag `--color` decides whether the output carries colors, and it is the only source of that choice.

use std::io::{IsTerminal, Write};

use clap::ColorChoice;

use crate::tools::split_lines;

/// The colors of the help and of the status lines, as clap uses them.
const RESET: &str = "\x1b[0m";
const GREEN_BOLD: &str = "\x1b[1;32m";
const CYAN_BOLD: &str = "\x1b[1;36m";
const YELLOW: &str = "\x1b[33m";
const RED_BOLD: &str = "\x1b[1;31m";

/// The values of the `--color` flag.
pub(crate) const COLOR_CHOICES: [&str; 3] = ["auto", "always", "never"];

/// Whether the output of a run carries colors, as `--color` decided it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Color {
    /// Colors when the standard output is a terminal.
    Auto,
    /// Colors in every output.
    Always,
    /// No colors.
    Never,
}

impl Color {
    /// The choice named by `value`, one of `COLOR_CHOICES`. An empty value is `auto`, which is the
    /// choice of a run whose command line names none.
    pub(crate) fn of(value: &str) -> Self {
        match value {
            "always" => Self::Always,
            "never" => Self::Never,
            _ => Self::Auto,
        }
    }

    /// Whether a run of this choice paints what it writes.
    fn paints(&self) -> bool {
        match self {
            Self::Always => true,
            Self::Never => false,
            Self::Auto => std::io::stdout().is_terminal(),
        }
    }

    /// The color choice of clap for the same flag, so that a help text takes the same colors as the
    /// status lines of the command. An `auto` run is decided here rather than by clap, which asks the
    /// environment of the run for its own answer.
    pub(crate) fn clap(&self) -> ColorChoice {
        if self.paints() {
            ColorChoice::Always
        } else {
            ColorChoice::Never
        }
    }
}

/// One run of the command line: whether its output may hold colors.
pub(crate) struct Out {
    color: bool,
}

impl Out {
    /// The output of a run of the color choice `choice`.
    pub(crate) fn new(choice: Color) -> Self {
        Self {
            color: choice.paints(),
        }
    }

    /// Wraps `s` in the color `c` when the output of the run takes colors.
    pub(crate) fn paint(&self, c: &str, s: &str) -> String {
        if !self.color {
            return s.to_string();
        }
        format!("{c}{s}{RESET}")
    }

    /// `s` in the green of a step that is done.
    pub(crate) fn green(&self, s: &str) -> String {
        self.paint(GREEN_BOLD, s)
    }

    /// `s` in the cyan of a command another command carries.
    pub(crate) fn cyan(&self, s: &str) -> String {
        self.paint(CYAN_BOLD, s)
    }

    /// `s` in the yellow of a placeholder.
    pub(crate) fn yellow(&self, s: &str) -> String {
        self.paint(YELLOW, s)
    }

    /// Reports a step of a command that is done, in green.
    pub(crate) fn step(&self, text: &str) {
        to_out(&format!("ok   {}", self.green(text)));
    }

    /// Reports a line that names what the command left for another command, in cyan.
    pub(crate) fn note(&self, text: &str) {
        to_out(&self.cyan(text));
    }

    /// Reports a step of a command that failed, in red.
    pub(crate) fn fail(&self, text: &str) {
        to_err(&format!("FAIL {}", self.paint(RED_BOLD, text)));
    }

    /// Writes one line of plain output.
    pub(crate) fn plain(&self, text: &str) {
        to_out(text);
    }

    /// Writes the output of a step, indented under the line that names it.
    pub(crate) fn echo(&self, out: &[u8]) {
        for line in split_lines(&String::from_utf8_lossy(out)) {
            let line = line.trim_end_matches([' ', '\t']);
            if line.is_empty() {
                continue;
            }
            to_err(&format!("     {line}"));
        }
    }
}

/// Writes `text` to the standard output. A line of report carries the error of its own write no
/// further. A command whose output ends in a closed pipe has still done every step of its work, as
/// `cargo xtask bench` behind a `head` does.
fn to_out(text: &str) {
    let _ = writeln!(std::io::stdout(), "{text}");
}

/// Writes `text` to the standard error, where the failure of a step and the output of it go.
fn to_err(text: &str) {
    let _ = writeln!(std::io::stderr(), "{text}");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reads each value of `--color`, and takes an empty value as auto.
    #[test]
    fn each_color_value_names_its_choice() {
        assert_eq!(Color::of(""), Color::Auto);
        assert_eq!(Color::of("auto"), Color::Auto);
        assert_eq!(Color::of("always"), Color::Always);
        assert_eq!(Color::of("never"), Color::Never);
    }

    /// Says that the flag alone decides the escapes of the output.
    ///
    /// - `always` paints even where the standard output is no terminal, which a test run is not.
    /// - `never` leaves the text as it is.
    #[test]
    fn the_flag_alone_decides_the_escapes_of_the_output() {
        let always = Out::new(Color::Always);
        assert_eq!(always.green("done"), format!("{GREEN_BOLD}done{RESET}"));
        let never = Out::new(Color::Never);
        assert_eq!(never.green("done"), "done");
        assert_eq!(never.paint(RED_BOLD, "bad"), "bad");
        assert_eq!(
            always.paint(RED_BOLD, "bad"),
            format!("{RED_BOLD}bad{RESET}")
        );
    }
}
