#![forbid(unsafe_code)]

use clap::{Parser, ValueEnum};
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use wasmedge_stable_diffusion::{
    Embedding, GenerationRequest, ImageFormat, ImageInputs, Lora, Session, SessionConfig,
};

#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
enum Mode {
    Txt2img,
    Img2img,
}

#[derive(Parser)]
#[command(
    version,
    about = "Generate PNG images with the WasmEdge Stable Diffusion plug-in"
)]
struct Args {
    /// Defaults to img2img when an initial image is supplied and txt2img otherwise.
    #[arg(short = 'M', long, value_enum)]
    mode: Option<Mode>,
    /// Full model under a read-only WASI preopen.
    #[arg(short, long, required_unless_present = "diffusion_model")]
    model: Option<String>,
    /// Standalone diffusion model under a read-only WASI preopen.
    #[arg(long)]
    diffusion_model: Option<String>,
    #[arg(long, visible_alias = "clip_l")]
    clip_l: Option<String>,
    #[arg(long, visible_alias = "clip_g")]
    clip_g: Option<String>,
    #[arg(long)]
    t5xxl: Option<String>,
    #[arg(long)]
    vae: Option<String>,
    #[arg(long)]
    taesd: Option<String>,
    #[arg(long)]
    control_net: Option<String>,
    #[arg(long)]
    upscale_model: Option<String>,
    /// Named embedding in the session. May be repeated.
    #[arg(long, value_name = "NAME=PATH", value_parser = parse_embedding)]
    embedding: Vec<Embedding>,
    #[arg(short = 't', long, allow_negative_numbers = true)]
    threads: Option<i32>,
    #[arg(long = "type")]
    weight_type: Option<String>,
    #[arg(long)]
    rng: Option<String>,
    #[arg(long, value_parser = ["auto", "cpu"])]
    device: Option<String>,
    #[arg(long)]
    clip_on_cpu: bool,
    #[arg(long)]
    vae_on_cpu: bool,
    #[arg(long)]
    control_net_cpu: bool,
    #[arg(long)]
    flash_attention: bool,
    #[arg(short, long, default_value = "cat with blue eyes")]
    prompt: String,
    #[arg(short = 'n', long, default_value = "")]
    negative_prompt: String,
    #[arg(short = 'W', long)]
    width: Option<u32>,
    #[arg(short = 'H', long)]
    height: Option<u32>,
    #[arg(short, long, allow_negative_numbers = true, default_value = "42")]
    seed: Option<i64>,
    #[arg(long)]
    steps: Option<u32>,
    #[arg(long)]
    cfg_scale: Option<f32>,
    #[arg(long)]
    guidance: Option<f32>,
    #[arg(long)]
    control_strength: Option<f32>,
    #[arg(long)]
    strength: Option<f32>,
    #[arg(long = "sampling-method", visible_alias = "sampler")]
    sampler: Option<String>,
    #[arg(long = "schedule", visible_alias = "scheduler")]
    scheduler: Option<String>,
    #[arg(long, allow_negative_numbers = true)]
    clip_skip: Option<i32>,
    #[arg(short, long)]
    batch_count: Option<u32>,
    #[arg(
        long,
        requires = "upscale_model",
        default_value_if("upscale_model", clap::builder::ArgPredicate::IsPresent, "1")
    )]
    upscale_repeats: Option<u32>,
    #[arg(long)]
    vae_tiling: bool,
    /// LoRA file and optional multiplier for this generation. May be repeated.
    #[arg(long, value_name = "PATH[=MULTIPLIER]", value_parser = parse_lora)]
    lora: Vec<Lora>,
    /// Initial PNG or JPEG, read by the guest.
    #[arg(short = 'i', long, required_if_eq("mode", "img2img"))]
    init_img: Option<PathBuf>,
    #[arg(long, requires = "init_img")]
    mask_image: Option<PathBuf>,
    #[arg(long, requires = "control_net")]
    control_image: Option<PathBuf>,
    /// Additional batch images use -2, -3, ... before the extension.
    #[arg(short, long, default_value = "/out/output.png")]
    output: PathBuf,
    /// Guest byte budget for each input or output image.
    #[arg(long, default_value_t = 128 * 1024 * 1024)]
    max_image_bytes: usize,
    /// Print the batch size and output byte lengths.
    #[arg(long)]
    debug: bool,
}

fn parse_embedding(value: &str) -> Result<Embedding, String> {
    let (name, path) = value.split_once('=').ok_or("expected NAME=PATH")?;
    if name.is_empty() || path.is_empty() {
        return Err("expected a nonempty embedding name and path".into());
    }
    Ok(Embedding {
        name: name.into(),
        path: path.into(),
    })
}

fn parse_lora(value: &str) -> Result<Lora, String> {
    let (path, multiplier) = match value.rsplit_once('=') {
        Some((path, weight)) => {
            let value: f32 = weight.parse().map_err(|_| "invalid LoRA multiplier")?;
            if !(-100.0..=100.0).contains(&value) {
                return Err("LoRA multiplier must be between -100 and 100".into());
            }
            (path, Some(value))
        }
        None => (value, None),
    };
    if path.is_empty() {
        return Err("expected a LoRA file path".into());
    }
    Ok(Lora {
        path: path.into(),
        multiplier,
    })
}

fn read_input(path: Option<&Path>, limit: usize) -> Result<Option<Vec<u8>>, Box<dyn Error>> {
    let Some(path) = path else { return Ok(None) };
    let limit = limit.min(i32::MAX as usize);
    let file = File::open(path).map_err(|err| format!("{}: {err}", path.display()))?;
    if file.metadata()?.len() > limit as u64 {
        return Err(format!("{} exceeds the {limit}-byte input limit", path.display()).into());
    }
    let mut bytes = Vec::new();
    // Enforce the limit while reading too. A file can grow after metadata().
    file.take(limit as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(format!("{} exceeds the {limit}-byte input limit", path.display()).into());
    }
    Ok(Some(bytes))
}

fn output_path(base: &Path, index: u32) -> io::Result<PathBuf> {
    if index == 0 {
        return Ok(base.to_owned());
    }
    let mut name = base
        .file_stem()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "expected an output filename"))?
        .to_owned();
    name.push(format!("-{}", index + 1));
    if let Some(ext) = base.extension() {
        name.push(".");
        name.push(ext);
    }
    Ok(base.with_file_name(name))
}

fn run(args: Args) -> Result<(), Box<dyn Error>> {
    if args.mode == Some(Mode::Txt2img) && args.init_img.is_some() {
        return Err("txt2img cannot use --init-img".into());
    }
    let cpu_modules = [
        (args.clip_on_cpu, "text_encoder"),
        (args.vae_on_cpu, "vae"),
        (args.control_net_cpu, "control_net"),
    ]
    .into_iter()
    .filter(|(enabled, _)| *enabled)
    .map(|(_, name)| name.to_owned())
    .collect();
    let config = SessionConfig {
        model_path: args.model,
        diffusion_model_path: args.diffusion_model,
        clip_l_path: args.clip_l,
        clip_g_path: args.clip_g,
        t5xxl_path: args.t5xxl,
        vae_path: args.vae,
        taesd_path: args.taesd,
        control_net_path: args.control_net,
        upscaler_model_path: args.upscale_model,
        embeddings: args.embedding,
        n_threads: args.threads.filter(|n| *n > 0).map(|n| n as u32),
        weight_type: args.weight_type.filter(|name| name != "count"),
        rng: args.rng,
        device: args.device,
        cpu_modules,
        flash_attention: args.flash_attention,
    };
    let request = GenerationRequest {
        prompt: args.prompt,
        negative_prompt: args.negative_prompt,
        width: args.width,
        height: args.height,
        seed: args.seed,
        steps: args.steps,
        cfg_scale: args.cfg_scale,
        guidance: args.guidance,
        control_strength: args.control_strength,
        strength: args.strength,
        sampler: args.sampler,
        scheduler: args.scheduler.filter(|name| name != "default"),
        clip_skip: args.clip_skip.filter(|n| *n > 0).map(|n| n as u32),
        batch_count: args.batch_count,
        upscale_repeats: args.upscale_repeats,
        vae_tiling: args.vae_tiling,
        loras: args.lora,
    };
    let mut session = Session::open(&config)?;
    let images = {
        let init = read_input(args.init_img.as_deref(), args.max_image_bytes)?;
        let mask = read_input(args.mask_image.as_deref(), args.max_image_bytes)?;
        let control = read_input(args.control_image.as_deref(), args.max_image_bytes)?;
        session.generate(
            &request,
            ImageInputs {
                init_image: init.as_deref(),
                mask_image: mask.as_deref(),
                control_image: control.as_deref(),
            },
        )?
    };
    if args.debug {
        eprintln!("Generated {} image(s)", images.count());
    }
    for index in 0..images.count() {
        let png = images.read(index, ImageFormat::Png, args.max_image_bytes)?;
        let path = output_path(&args.output, index)?;
        fs::write(&path, &png).map_err(|err| format!("{}: {err}", path.display()))?;
        if args.debug {
            eprintln!("{} ({} bytes)", path.display(), png.len());
        }
        println!("{}", path.display());
    }
    Ok(session.close()?)
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_accepts_split_models_and_signed_seeds() {
        let args = Args::try_parse_from([
            "sd",
            "--diffusion-model",
            "/models/model",
            "--seed",
            "-9223372036854775808",
        ])
        .unwrap();
        assert!(args.model.is_none());
        assert_eq!(args.seed, Some(i64::MIN));
        assert!(Args::try_parse_from(["sd", "-m", "/models/model", "-M", "img2img"]).is_err());
        assert!(Args::try_parse_from(["sd", "-m", "/models/model", "-M", "convert"]).is_err());
    }

    #[test]
    fn batch_paths_preserve_directory_and_extension() {
        let base = Path::new("/out/my.image.png");
        assert_eq!(output_path(base, 0).unwrap(), base);
        assert_eq!(
            output_path(base, 1).unwrap(),
            Path::new("/out/my.image-2.png")
        );
        assert_eq!(
            output_path(Path::new("image"), 2).unwrap(),
            Path::new("image-3")
        );
    }

    #[test]
    fn requesting_an_upscaler_defaults_to_one_pass() {
        let base = Args::try_parse_from(["sd", "-m", "/models/m"]).unwrap();
        assert_eq!(base.upscale_repeats, None);
        assert_eq!(base.seed, Some(42));
        let up = Args::try_parse_from(["sd", "-m", "/models/m", "--upscale-model", "/models/up"])
            .unwrap();
        assert_eq!(up.upscale_repeats, Some(1));
    }
}
