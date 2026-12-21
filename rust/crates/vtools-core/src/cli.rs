use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

use crate::dataset_check::{run_dataset_check, DatasetCheckArgs};
use crate::diagnose_eval::{run_diagnose_eval, DiagnoseEvalArgs};
use crate::filename_convert::{run_filename_convert, FilenameConvertArgs};
use crate::image_resize::{run_image_resize, ImageResizeArgs};
use crate::pt_inspect::run_pt_inspect;
use crate::video_extract::{run_video_extract, VideoExtractArgs};
use crate::workspace_clean::{run_workspace_clean, WorkspaceCleanArgs};

#[derive(Parser)]
#[command(
    name = "vtools-core",
    version,
    about = "High-performance multi-threaded Rust offline core for vtools"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Read-only Ultralytics YOLO detection dataset quality audit (multi-threaded)
    DatasetCheck {
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        output_root: Option<PathBuf>,
        #[arg(long, default_value_t = 8)]
        sample_count: usize,
        /// Perceptual dHash Hamming distance threshold for near-duplicate / video-frame leak checks (0 disables)
        #[arg(long, default_value_t = 4)]
        near_dup_hamming: u32,
        /// Minimum Laplacian variance sharpness threshold (0 disables blur warnings)
        #[arg(long, default_value_t = 0.0)]
        min_sharpness: f64,
    },

    /// Multi-threaded SIMD batch image resize (fit / stretch / crop)
    ImageResize {
        #[arg(short = 'i', long)]
        input: PathBuf,
        #[arg(short = 'o', long)]
        output_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 1024)]
        width: u32,
        #[arg(long, default_value_t = 1024)]
        height: u32,
        #[arg(long, default_value = "fit")]
        mode: String,
        #[arg(long)]
        recursive: bool,
        #[arg(long)]
        overwrite: bool,
        #[arg(long, default_value = "same")]
        output_format: String,
        #[arg(long, default_value_t = 95)]
        jpeg_quality: u8,
    },

    /// Batch rename images, YOLO labels, and COCO JSON annotations safely
    FilenameConvert {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long, default_value = "images")]
        dataset_format: String,
        #[arg(long)]
        labels_dir: Option<PathBuf>,
        #[arg(long)]
        coco_json: Option<PathBuf>,
        #[arg(long, default_value_t = true, action = clap::ArgAction::SetTrue)]
        recursive: bool,
        #[arg(long, conflicts_with = "recursive")]
        no_recursive: bool,
        #[arg(long)]
        include_hidden: bool,
        #[arg(long)]
        extensions: Option<String>,
        #[arg(long, default_value = "08-{index:02d}")]
        template: String,
        #[arg(long, default_value = "")]
        prefix: String,
        #[arg(long, default_value = "")]
        suffix: String,
        #[arg(long, default_value_t = 1)]
        start: i64,
        #[arg(long)]
        digits: Option<usize>,
        #[arg(long)]
        lowercase_ext: bool,
        #[arg(long)]
        allow_unreferenced: bool,
        #[arg(long)]
        plan: Option<PathBuf>,
        #[arg(long)]
        apply: bool,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        yes: bool,
    },

    /// Framework-independent object detection diagnostics evaluation engine
    DiagnoseEval {
        #[arg(long)]
        gt: PathBuf,
        #[arg(long)]
        pred: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value = "auto")]
        gt_format: String,
        #[arg(long, default_value = "auto")]
        pred_format: String,
        #[arg(long, default_value = "val")]
        split: String,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        base_dir: Option<PathBuf>,
    },

    /// Smart FFmpeg-backed video frame extractor with blur filtering, dHash dedup & collision-free naming
    VideoExtract {
        #[arg(short = 'i', long)]
        input: PathBuf,
        #[arg(short = 'o', long)]
        output_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 8)]
        every_n: usize,
        #[arg(long, default_value_t = 0)]
        start_frame: usize,
        #[arg(long)]
        end_frame: Option<usize>,
        #[arg(long)]
        recursive: bool,
        #[arg(long, default_value = ".jpg")]
        extension: String,
        #[arg(long, default_value_t = 95)]
        jpeg_quality: u8,
        #[arg(long)]
        overwrite: bool,
        #[arg(long)]
        smart: bool,
        #[arg(long)]
        dedup_hamming: Option<u32>,
        #[arg(long)]
        min_sharpness: Option<f64>,
        #[arg(long, default_value = "auto")]
        naming: String,
        #[arg(long)]
        prefix: Option<String>,
    },

    /// Sub-5ms static PyTorch .pt checkpoint pickle module inspector
    PtInspect {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long)]
        search_root: Vec<PathBuf>,
    },

    /// Read-only workspace junk & duplicate weight auditor (pass --apply to delete/hardlink)
    WorkspaceClean {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        output_root: Option<PathBuf>,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        clean_temps: bool,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        clean_run_venvs: bool,
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        clean_redundant_zips: bool,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        hardlink_weights: bool,
        #[arg(long)]
        apply: bool,
    },
}

pub fn run_cli_from<I, T>(args: I) -> ExitCode
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let cli = Cli::parse_from(args);
    execute(cli.command)
}

pub fn execute(command: Commands) -> ExitCode {
    match command {
        Commands::DatasetCheck {
            data,
            output_root,
            sample_count,
            near_dup_hamming,
            min_sharpness,
        } => match run_dataset_check(&DatasetCheckArgs {
            data,
            output_root,
            sample_count,
            near_dup_hamming,
            min_sharpness,
        }) {
            Ok(outcome) => ExitCode::from(outcome.exit_code as u8),
            Err(err) => {
                eprintln!("检查失败：{err}");
                ExitCode::from(2)
            }
        },
        Commands::ImageResize {
            input,
            output_dir,
            width,
            height,
            mode,
            recursive,
            overwrite,
            output_format,
            jpeg_quality,
        } => match run_image_resize(&ImageResizeArgs {
            input,
            output_dir,
            width,
            height,
            mode,
            recursive,
            overwrite,
            output_format,
            jpeg_quality,
        }) {
            Ok(_) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("错误：{err}");
                ExitCode::from(1)
            }
        },
        Commands::FilenameConvert {
            dir,
            dataset_format,
            labels_dir,
            coco_json,
            recursive,
            no_recursive,
            include_hidden,
            extensions,
            template,
            prefix,
            suffix,
            start,
            digits,
            lowercase_ext,
            allow_unreferenced,
            plan,
            apply,
            dry_run,
            yes,
        } => match run_filename_convert(&FilenameConvertArgs {
            dir,
            dataset_format,
            labels_dir,
            coco_json,
            recursive: if no_recursive { false } else { recursive },
            include_hidden,
            extensions,
            template,
            prefix,
            suffix,
            start,
            digits,
            lowercase_ext,
            allow_unreferenced,
            plan,
            apply: apply && !dry_run,
            yes,
        }) {
            Ok(_) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("错误：{err}");
                ExitCode::from(1)
            }
        },
        Commands::DiagnoseEval {
            gt,
            pred,
            output,
            gt_format,
            pred_format,
            split,
            config,
            base_dir,
        } => match run_diagnose_eval(&DiagnoseEvalArgs {
            gt,
            pred,
            output,
            gt_format,
            pred_format,
            split,
            config,
            base_dir,
        }) {
            Ok(_) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("错误：{err}");
                ExitCode::from(2)
            }
        },
        Commands::VideoExtract {
            input,
            output_dir,
            every_n,
            start_frame,
            end_frame,
            recursive,
            extension,
            jpeg_quality,
            overwrite,
            smart,
            dedup_hamming,
            min_sharpness,
            naming,
            prefix,
        } => match run_video_extract(&VideoExtractArgs {
            input,
            output_dir,
            every_n,
            start_frame,
            end_frame,
            recursive,
            extension,
            jpeg_quality,
            overwrite,
            smart,
            dedup_hamming,
            min_sharpness,
            naming,
            prefix,
        }) {
            Ok(_) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("错误：{err}");
                ExitCode::from(1)
            }
        },
        Commands::PtInspect {
            weights,
            search_root,
        } => match run_pt_inspect(&weights, &search_root) {
            Ok(_) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("预检失败：{err}");
                ExitCode::from(1)
            }
        },
        Commands::WorkspaceClean {
            root,
            output_root,
            clean_temps,
            clean_run_venvs,
            clean_redundant_zips,
            hardlink_weights,
            apply,
        } => match run_workspace_clean(&WorkspaceCleanArgs {
            root,
            output_root,
            clean_temps,
            clean_run_venvs,
            clean_redundant_zips,
            hardlink_weights,
            apply,
        }) {
            Ok(_) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("错误：{err}");
                ExitCode::from(1)
            }
        },
    }
}
