use std::process::ExitCode;

fn main() -> ExitCode {
    vtools_core::cli::run_cli_from(std::env::args_os())
}
