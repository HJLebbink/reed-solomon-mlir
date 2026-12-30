//! The developer tool of this repository, run as `cargo xtask <command>` from `rust/`. docs/xtask.md describes the
//! commands.
//!
//! The exit status is 0 when the command ran, 1 when it failed, and 2 when the command line was wrong.

use std::process::ExitCode;

use clap::{ColorChoice, Parser, Subcommand};

mod asm;
mod bench;
mod cbit;
mod cli;
mod extract;
mod gf;
mod goasm;
mod kernels;
mod leo;
mod lower;
mod netfile;
mod rows;
mod rustasm;
mod search;
mod searchnet;
mod test;
mod tools;
mod upstream;
mod work;
mod xor;

/// The developer tool of the kernels. docs/xtask.md describes every command
#[derive(Parser)]
#[command(name = "xtask", version, arg_required_else_help = true)]
struct Cli {
    /// Color the output
    #[arg(long, value_name = "WHEN", global = true, default_value_t)]
    color: ColorChoice,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Write the generated files of the Go package and of the Rust crate
    Lower(lower::LowerCmd),
    /// Check the Rust workspace, or the Go package that --out names
    Test(test::TestCmd),
    /// Write the vector file of the Rust crate again, from upstream
    Vectors(upstream::VectorsCmd),
    /// Time the Go package against another tree or against upstream
    Bench(bench::BenchCmd),
    /// Find the fastest kernel of a shape
    #[command(subcommand)]
    Search(Search),
}

#[derive(Subcommand)]
enum Search {
    /// Lower the variants of an architecture and write those worth timing
    Gen(search::SearchGenCmd),
    /// Read the output of the benchmark and print the winner per shape
    Pick(search::SearchPickCmd),
    /// Remove the files that gen wrote
    Clean(search::SearchCleanCmd),
    /// Search the XOR network of a coefficient-bit shape
    Net(searchnet::SearchNetCmd),
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let x = cli::Out::new(cli.color);
    let ran = match cli.command {
        Command::Lower(cmd) => cmd.run(&x),
        Command::Test(cmd) => cmd.run(&x),
        Command::Vectors(cmd) => cmd.run(&x),
        Command::Bench(cmd) => cmd.run(&x),
        Command::Search(Search::Gen(cmd)) => cmd.run(&x),
        Command::Search(Search::Pick(cmd)) => cmd.run(&x),
        Command::Search(Search::Clean(cmd)) => cmd.run(&x),
        Command::Search(Search::Net(cmd)) => cmd.run(&x),
    };
    match ran {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            x.fail(&e);
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    /// clap checks a command only when it builds it, so a wrong flag would fail the first run of its command.
    #[test]
    fn the_command_line_is_sound() {
        super::Cli::command().debug_assert();
    }
}
