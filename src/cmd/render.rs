use super::write;
use crate::cache::{self, Manifest};
use crate::media;
use clap::{Args, Subcommand};
use rayon::prelude::*;
use serde::Serialize;
use std::path::{Path, PathBuf};
use ufsc::error::{Result, UfscError};
use ufsc::families::{grid_messages, upright};
use ufsc::{render, transforms, AUDIO_RATE};

#[derive(Args)]
pub struct Options {
    #[command(subcommand)]
    pub target: Target,
    /// Output directory for rendered PNG, PLY, and WAV files.
    #[arg(long, global = true, default_value = "out/render")]
    pub out_dir: PathBuf,
    /// Print JSON instead of the text summary.
    #[arg(long, global = true)]
    pub json: bool,
}

#[derive(Subcommand)]
pub enum Target {
    /// Render HARVEST's conformal 700x700 PNG plus rows 630..699 RGB 3D point cloud PLY and 3-view ortho PNG.
    Harvest {
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long, default_value_t = 512)]
        panel_size: u32,
    },
    /// Render GOLDEN's composite PNG and its four (y%2, x%2) sublattice PNGs.
    Golden {
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long, default_value_t = 769)]
        width: usize,
        /// Use constant-frame-rate decoding instead of passthrough frames.
        #[arg(long)]
        steady: bool,
    },
    /// Render PORT (332x332), RUN (449x449), and NODE (699x299) grid-message PNGs.
    GridMessages {
        #[arg(long)]
        port: Option<PathBuf>,
        #[arg(long)]
        run: Option<PathBuf>,
        #[arg(long)]
        node: Option<PathBuf>,
    },
    /// Render aligned UPRIGHT and averaged DELOCK grayscale PNGs.
    Upright {
        #[arg(long)]
        upright: Option<PathBuf>,
        #[arg(long)]
        delock: Option<PathBuf>,
    },
    /// Render any recording's per-frame RGBs as a binary PLY point cloud and 3-view ortho PNG.
    Rgb3d {
        /// Manifest recording ID (e.g. locus_0, dual_5, fend_5, fond_0).
        #[arg(long)]
        recording: Option<String>,
        /// Local video path instead of a manifest recording.
        #[arg(long)]
        input: Option<PathBuf>,
        /// Base output filename (defaults to recording ID or input file stem).
        #[arg(long)]
        name: Option<String>,
        #[arg(long, default_value_t = 512)]
        panel_size: u32,
        /// Use constant-frame-rate decoding instead of passthrough frames.
        #[arg(long)]
        steady: bool,
    },
    /// Fold any recording's per-frame RGBs into a 2D composite PNG of width W.
    Raster {
        /// Manifest recording ID.
        #[arg(long)]
        recording: Option<String>,
        /// Local video path instead of a manifest recording.
        #[arg(long)]
        input: Option<PathBuf>,
        /// Raster width in pixels.
        #[arg(long)]
        width: usize,
        /// Base output filename (defaults to recording ID or input file stem).
        #[arg(long)]
        name: Option<String>,
        /// Use constant-frame-rate decoding instead of passthrough frames.
        #[arg(long)]
        steady: bool,
    },
    /// Extract 50 Stabilitory Newing bar heights per frame and render the min-law inverted RGB PNG.
    SnBars {
        /// Manifest recording ID.
        #[arg(long)]
        recording: Option<String>,
        /// Local video path instead of a manifest recording.
        #[arg(long)]
        input: Option<PathBuf>,
        /// Raster width in pixels (e.g. 100 for BROTHER, 128 for RATE, 365 for BELT).
        #[arg(long)]
        width: usize,
        /// Base output filename (defaults to recording ID or input file stem).
        #[arg(long)]
        name: Option<String>,
    },
    /// Reconstruct audio as PCM-16 WAV with optional speed, polarity inversion, and pan-nulling.
    Audio {
        /// Manifest recording ID (presets: loyal -> 12.106x + invert; brine_* -> pan-null 0.60).
        #[arg(long)]
        recording: Option<String>,
        /// Local media path instead of a manifest recording.
        #[arg(long)]
        input: Option<PathBuf>,
        /// Base output filename (defaults to recording ID or input file stem).
        #[arg(long)]
        name: Option<String>,
        /// Playback speed multiplier (e.g. 12.106 for LOYAL, 1.25 for CREM, 1.55 for DEPTH).
        #[arg(long)]
        speed: Option<f64>,
        /// Invert sample polarity (-x).
        #[arg(long)]
        invert: bool,
        /// Compute R - k * L pan-null cancellation from stereo audio.
        #[arg(long)]
        pan_null: Option<f32>,
        #[arg(long, default_value_t = AUDIO_RATE)]
        sample_rate: u32,
    },
    /// Subtract optimal scale of FOND 0 right channel from MAX_TEND and write malform_freebird3.wav.
    MalformFreebird {
        #[arg(long)]
        max_tend: Option<PathBuf>,
        #[arg(long)]
        fond: Option<PathBuf>,
        /// Override least-squares cancellation scale (auto-estimated when omitted).
        #[arg(long)]
        scale: Option<f32>,
        #[arg(long, default_value_t = AUDIO_RATE)]
        sample_rate: u32,
    },
}

#[derive(Serialize)]
struct Artifact {
    path: PathBuf,
    kind: &'static str,
    detail: String,
}

fn resolve_input(
    manifest_path: &Path,
    cache_dir: &Path,
    input: Option<&Path>,
    id: &str,
) -> Result<PathBuf> {
    if let Some(path) = input {
        return Ok(path.to_path_buf());
    }
    let manifest = Manifest::load(manifest_path)?;
    Ok(cache::fetch(manifest.entry(id)?, cache_dir, None)?.path)
}

fn resolve_source(
    manifest_path: &Path,
    cache_dir: &Path,
    recording: Option<&str>,
    input: Option<&Path>,
    name: Option<&str>,
) -> Result<(PathBuf, String)> {
    let (path, default_name) = match (input, recording) {
        (Some(p), rec) => {
            let stem = rec.map(ToOwned::to_owned).unwrap_or_else(|| {
                p.file_stem()
                    .map_or_else(|| "render".to_owned(), |s| s.to_string_lossy().into_owned())
            });
            (p.to_path_buf(), stem)
        }
        (None, Some(id)) => (
            resolve_input(manifest_path, cache_dir, None, id)?,
            id.to_owned(),
        ),
        (None, None) => {
            return Err(UfscError::InvalidFormat(
                "supply either --recording <ID> or --input <PATH>".into(),
            ));
        }
    };
    let stem = name.map_or(default_name, ToOwned::to_owned);
    Ok((path, stem))
}

fn save_png_rgb(path: &Path, width: u32, height: u32, rgb: &[u8]) -> Result<Artifact> {
    let mut buf = Vec::new();
    render::write_png_rgb(width, height, rgb, &mut buf)?;
    write(path, &buf)?;
    Ok(Artifact {
        path: path.to_path_buf(),
        kind: "png",
        detail: format!("{width}x{height} rgb"),
    })
}

fn save_png_gray(path: &Path, width: u32, height: u32, gray: &[u8]) -> Result<Artifact> {
    let mut buf = Vec::new();
    render::write_png_gray(width, height, gray, &mut buf)?;
    write(path, &buf)?;
    Ok(Artifact {
        path: path.to_path_buf(),
        kind: "png",
        detail: format!("{width}x{height} gray"),
    })
}

fn save_ply_and_ortho(
    out_dir: &Path,
    stem: &str,
    points: &[transforms::RgbPoint],
    panel_size: u32,
) -> Result<[Artifact; 2]> {
    let ply_path = out_dir.join(format!("{stem}.ply"));
    let mut ply_buf = Vec::new();
    transforms::write_ply_binary_le(points, &mut ply_buf)
        .map_err(|err| UfscError::InvalidFormat(format!("ply write: {err}")))?;
    write(&ply_path, &ply_buf)?;

    let (ow, oh, ortho_rgb) = render::project_points_ortho(points, panel_size);
    let ortho_path = out_dir.join(format!("{stem}_ortho.png"));
    let ortho = save_png_rgb(&ortho_path, ow, oh, &ortho_rgb)?;
    Ok([
        Artifact {
            path: ply_path,
            kind: "ply",
            detail: format!("{} points", points.len()),
        },
        ortho,
    ])
}

fn save_wav(path: &Path, sample_rate: u32, samples: &[f32]) -> Result<Artifact> {
    let mut buf = Vec::new();
    render::write_wav_pcm16(sample_rate, 1, samples, &mut buf)?;
    write(path, &buf)?;
    let secs = samples.len() as f64 / f64::from(sample_rate);
    Ok(Artifact {
        path: path.to_path_buf(),
        kind: "wav",
        detail: format!(
            "{sample_rate}Hz mono | {:.2}s ({} samples)",
            secs,
            samples.len()
        ),
    })
}

fn decode_colors(path: &Path, steady: bool) -> Result<Vec<[u8; 3]>> {
    if steady {
        media::steady_colors(path)
    } else {
        media::colors(path)
    }
}

pub fn run(options: &Options, manifest_path: &Path, cache_dir: &Path) -> Result<()> {
    let artifacts = match &options.target {
        Target::Harvest { input, panel_size } => {
            let path = resolve_input(manifest_path, cache_dir, input.as_deref(), "harvest")?;
            let frames = media::steady_colors(&path)?;
            let (w, h, rgb) = render::harvest_square_700(&frames);
            let main_png = save_png_rgb(
                &options.out_dir.join(format!("harvest_{w}x{h}.png")),
                w,
                h,
                &rgb,
            )?;
            let band = render::harvest_band_points(&frames);
            let [ply, ortho] =
                save_ply_and_ortho(&options.out_dir, "harvest_band", &band, *panel_size)?;
            vec![main_png, ply, ortho]
        }
        Target::Golden {
            input,
            width,
            steady,
        } => {
            let path = resolve_input(manifest_path, cache_dir, input.as_deref(), "golden")?;
            let frames = decode_colors(&path, *steady)?;
            let (w, h, rgb) = render::composite_raster_rgb(&frames, *width);
            let mut out = vec![save_png_rgb(
                &options.out_dir.join(format!("golden_{w}x{h}.png")),
                w,
                h,
                &rgb,
            )?];
            let subs = render::golden_sublattices(&rgb, w as usize, h as usize);
            let names = ["00", "01", "10", "11"];
            for (tag, (sw, sh, srgb)) in names.into_iter().zip(subs) {
                out.push(save_png_rgb(
                    &options.out_dir.join(format!("golden_sub{tag}.png")),
                    sw,
                    sh,
                    &srgb,
                )?);
            }
            out
        }
        Target::GridMessages { port, run, node } => {
            let specs = [
                ("port", port.as_deref()),
                ("run", run.as_deref()),
                ("node", node.as_deref()),
            ];
            let paths: Vec<(&str, PathBuf)> = specs
                .into_iter()
                .map(|(id, p)| Ok((id, resolve_input(manifest_path, cache_dir, p, id)?)))
                .collect::<Result<_>>()?;
            paths
                .par_iter()
                .map(|(id, path)| {
                    let frames = media::colors(path)?;
                    let (w, _rows, cells) = grid_messages::decode_raster(&frames)?;
                    let (rw, rh, rgb) = render::composite_raster_rgb(&cells, w);
                    save_png_rgb(
                        &options.out_dir.join(format!("{id}_{rw}x{rh}.png")),
                        rw,
                        rh,
                        &rgb,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        }
        Target::Upright {
            upright: upright_in,
            delock: delock_in,
        } => {
            let up_path =
                resolve_input(manifest_path, cache_dir, upright_in.as_deref(), "upright")?;
            let dl_path = resolve_input(manifest_path, cache_dir, delock_in.as_deref(), "delock")?;
            let (up_res, dl_res) = rayon::join(
                || -> Result<Artifact> {
                    let frames = media::gray_frames(&up_path)?;
                    let (w, h) = frames.size;
                    let avg = upright::aligned_average(&frames.pixels, w, h)?;
                    save_png_gray(
                        &options.out_dir.join("upright.png"),
                        w as u32,
                        h as u32,
                        &avg,
                    )
                },
                || -> Result<Artifact> {
                    let frames = media::gray_frames(&dl_path)?;
                    let (w, h) = frames.size;
                    let avg = upright::mean_frame(&frames.pixels, w, h)?;
                    save_png_gray(
                        &options.out_dir.join("delock.png"),
                        w as u32,
                        h as u32,
                        &avg,
                    )
                },
            );
            vec![up_res?, dl_res?]
        }
        Target::Rgb3d {
            recording,
            input,
            name,
            panel_size,
            steady,
        } => {
            let (path, stem) = resolve_source(
                manifest_path,
                cache_dir,
                recording.as_deref(),
                input.as_deref(),
                name.as_deref(),
            )?;
            let frames = decode_colors(&path, *steady)?;
            let points = transforms::rgb_to_points(&frames, |_i, rgb| rgb);
            Vec::from(save_ply_and_ortho(
                &options.out_dir,
                &stem,
                &points,
                *panel_size,
            )?)
        }
        Target::Raster {
            recording,
            input,
            width,
            name,
            steady,
        } => {
            let (path, stem) = resolve_source(
                manifest_path,
                cache_dir,
                recording.as_deref(),
                input.as_deref(),
                name.as_deref(),
            )?;
            let frames = decode_colors(&path, *steady)?;
            let (w, h, rgb) = render::composite_raster_rgb(&frames, *width);
            vec![save_png_rgb(
                &options.out_dir.join(format!("{stem}_w{width}.png")),
                w,
                h,
                &rgb,
            )?]
        }
        Target::SnBars {
            recording,
            input,
            width,
            name,
        } => {
            let (path, stem) = resolve_source(
                manifest_path,
                cache_dir,
                recording.as_deref(),
                input.as_deref(),
                name.as_deref(),
            )?;
            let frames = media::gray_frames(&path)?;
            let (fw, fh) = frames.size;
            let frame_len = fw.saturating_mul(fh);
            if frame_len == 0 || frames.pixels.len() < frame_len {
                return Err(UfscError::InvalidFormat("no video frames decoded".into()));
            }
            let bars: Vec<[u8; 50]> = frames
                .pixels
                .par_chunks_exact(frame_len)
                .map(|frame| render::extract_sn_bar_heights(frame, fw, fh))
                .collect();
            let (w, h, rgb) = render::sn_min_law_invert(&bars, *width);
            vec![save_png_rgb(
                &options.out_dir.join(format!("{stem}_sn.png")),
                w,
                h,
                &rgb,
            )?]
        }
        Target::Audio {
            recording,
            input,
            name,
            speed,
            invert,
            pan_null,
            sample_rate,
        } => {
            let (path, stem) = resolve_source(
                manifest_path,
                cache_dir,
                recording.as_deref(),
                input.as_deref(),
                name.as_deref(),
            )?;
            let rec = recording.as_deref();
            let is_loyal = rec == Some("loyal");
            let is_brine = rec.is_some_and(|r| r.starts_with("brine_"));
            let eff_speed = speed.unwrap_or(if is_loyal { 12.106 } else { 1.0 });
            let eff_invert = *invert || is_loyal;
            let eff_pan_null = pan_null.or_else(|| is_brine.then_some(0.60));

            let base = if let Some(k) = eff_pan_null {
                let stereo = media::stereo(&path, *sample_rate)?;
                render::pan_null(&stereo.left, &stereo.right, k)
            } else {
                media::mono(&path, *sample_rate)?
            };
            let processed = if (eff_speed - 1.0).abs() > 1e-9 || eff_invert {
                render::resample_linear_speed(&base, eff_speed, eff_invert)
            } else {
                base
            };
            vec![save_wav(
                &options.out_dir.join(format!("{stem}.wav")),
                *sample_rate,
                &processed,
            )?]
        }
        Target::MalformFreebird {
            max_tend,
            fond,
            scale,
            sample_rate,
        } => {
            let mt_path = resolve_input(manifest_path, cache_dir, max_tend.as_deref(), "max_tend")?;
            let fd_path = resolve_input(manifest_path, cache_dir, fond.as_deref(), "fond_0")?;
            let (mt_res, fd_res) = rayon::join(
                || media::mono(&mt_path, *sample_rate),
                || media::stereo(&fd_path, *sample_rate),
            );
            let max_tend_pcm = mt_res?;
            let fond_right = fd_res?.right;
            let k = scale
                .unwrap_or_else(|| render::optimal_cancellation_scale(&fond_right, &max_tend_pcm));
            let residual = render::pan_null(&fond_right, &max_tend_pcm, k);
            let mut artifact = save_wav(
                &options.out_dir.join("malform_freebird3.wav"),
                *sample_rate,
                &residual,
            )?;
            artifact.detail = format!("{} | k={k:.4}", artifact.detail);
            vec![artifact]
        }
    };

    if options.json {
        println!("{}", serde_json::to_string_pretty(&artifacts)?);
    } else {
        for item in &artifacts {
            println!("{} | {} | {}", item.kind, item.path.display(), item.detail);
        }
    }
    Ok(())
}
