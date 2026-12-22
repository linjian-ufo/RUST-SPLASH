use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    env, fs,
    io::Read,
    net::Ipv4Addr,
    path::{Path, PathBuf},
    time::Duration,
};

pub const DEFAULT_CTX: u32 = 524288;
#[derive(Parser)]
#[command(
    version,
    about = "RUST-SPLASH · Windows and Linux / Rust + CUDA 13.5 / Tree-DFlash2",
    disable_help_subcommand = true
)]
pub struct Cli {
    #[arg(
        long,
        global = true,
        help = "Model catalog path. Defaults to models.json beside the executable"
    )]
    pub config: Option<PathBuf>,
    #[command(subcommand)]
    pub command: Option<Action>,
}
#[derive(Subcommand)]
pub enum Action {
    #[command(about = "Run the model and local chat interface")]
    Serve(Box<Serve>),
    #[command(about = "List model IDs and check model and projector files")]
    List,
    #[command(about = "Check model files, CUDA driver, runtime libraries and API key file")]
    Doctor,
    #[command(about = "Run a CUDA kernel without loading a model or reading an API key")]
    Gpu,
    #[command(about = "Stop an idle RUST-SPLASH server")]
    Stop {
        #[arg(long, default_value_t = 8080)]
        port: u16,
    },
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum Drafter {
    #[default]
    #[value(alias = "dflash2")]
    Auto,
    #[value(name = "tree-dflash2")]
    TreeDflash2,
    Splash,
}

#[derive(Clone, Debug, Args)]
pub struct Serve {
    #[arg(
        short,
        long,
        default_value = "1",
        help = "Model number, ID, or custom name when using --model-dir"
    )]
    pub model: String,
    #[arg(long)]
    pub model_dir: Option<PathBuf>,
    #[arg(
        long,
        visible_alias = "drafter-path",
        help = "Directory containing DFlash2 config.json and safetensors weights"
    )]
    pub draft_model: Option<PathBuf>,
    #[arg(
        long,
        value_enum,
        default_value = "auto",
        ignore_case = true,
        help = "Select Tree-DFlash2 when compatible (auto), require the 5/8-row policy (tree-dflash2) or use the original Splash policy (splash)"
    )]
    pub drafter: Drafter,
    #[arg(long)]
    pub mmproj: Option<PathBuf>,
    #[arg(long)]
    pub lora: Option<PathBuf>,
    #[arg(long)]
    pub language_only: bool,
    #[arg(long,default_value="512K",value_parser=context)]
    pub max_context: u32,
    #[arg(long,default_value="10m",value_parser=duration)]
    pub idle_release: Duration,
    #[arg(long, default_value = "127.0.0.1")]
    pub host: Ipv4Addr,
    #[arg(long,default_value_t=8080,value_parser=clap::value_parser!(u16).range(1..))]
    pub port: u16,
    #[arg(long)]
    pub no_browser: bool,
    #[arg(long)]
    pub no_webui: bool,
    #[arg(long)]
    pub api_key_file: Option<PathBuf>,
    #[arg(long,help="GPU memory budget for weights and workspace, e.g. 44G",value_parser=budget)]
    pub max_memory: Option<u64>,
    #[arg(
        long,
        help = "Stage per-layer embedding tables on the CPU for comparison"
    )]
    pub host_ple: bool,
    #[arg(
        long,
        help = "Disable Q8_0 to Q4 acceleration for the DFlash2 draft. Main model precision is unchanged"
    )]
    pub no_draft_q4: bool,
    #[arg(long, conflicts_with_all = ["draft_model", "suffix"], help = "Disable draft weights for all profiles to reduce memory use")]
    pub no_draft: bool,
    #[arg(long, help = "Combine DFlash2 with suffix matching for repeated text")]
    pub suffix: bool,
    #[arg(long, help = "Use linear DFlash2 verification instead of a tree")]
    pub linear: bool,
    #[arg(long)]
    pub gpu_embed: bool,
    #[arg(
        long,
        help = "Use a fixed verification tree without online calibration"
    )]
    pub no_calibration: bool,
    #[arg(
        long,
        help = "Use the previous draft probabilities to size the verification tree"
    )]
    pub lagged_budget: bool,
    #[arg(
        long,
        conflicts_with = "lagged_budget",
        help = "Choose the tree with the highest expected tokens per millisecond using measured durations"
    )]
    pub step_table: bool,
    #[arg(
        long,
        default_value_t = 1.0,
        help = "Relative cost per additional verification row, from 0.1 to 3.0"
    )]
    pub budget_scale: f32,
    #[arg(long,value_parser=clap::value_parser!(u8).range(2..=8),help="Minimum verification rows for the original Splash policy (default 4)")]
    pub min_rows: Option<u8>,
    #[arg(long,default_value_t=0,value_parser=clap::value_parser!(u32).range(0..=16384))]
    pub prefill_chunk: u32,
    #[arg(long,visible_alias="draft-tokens",default_value_t=0,value_parser=clap::value_parser!(u8).range(0..=7),
        help="Use 0 for automatic sizing, 7 for the full draft block or 1–6 for linear DFlash2")]
    pub draft_len: u8,
    #[arg(long, default_value_t = 1.25)]
    pub tree_temp: f32,
    #[arg(long, default_value_t = 0.95)]
    pub decay: f32,
    #[arg(long,default_value_t=4,value_parser=clap::value_parser!(u8).range(1..=4))]
    pub width: u8,
}
impl Serve {
    fn use_seppia_tree(&self) -> bool {
        self.drafter != Drafter::Splash
            && !self.no_draft
            && !self.linear
            && !self.no_calibration
            && !self.lagged_budget
            && !self.step_table
            && self.min_rows.is_none()
            && self.budget_scale == 1.
            && self.width > 1
            && matches!(self.draft_len, 0 | 7)
    }
}
fn context(s: &str) -> Result<u32, String> {
    let s = s.trim().to_ascii_lowercase();
    let n = if let Some(k) = s.strip_suffix('k') {
        k.parse::<u32>().ok().and_then(|i| i.checked_mul(1024))
    } else {
        s.parse().ok()
    };
    n.filter(|x| (1024..=1048576).contains(x))
        .ok_or("Context size must be between 1024 and 1048576 tokens".into())
}
fn duration(s: &str) -> Result<Duration, String> {
    if s == "off" || s == "0" {
        return Ok(Duration::ZERO);
    }
    let (val, mul) = if let Some(t) = s.strip_suffix('m') {
        (t, 60)
    } else if let Some(t) = s.strip_suffix('h') {
        (t, 3600)
    } else {
        (s.trim_end_matches('s'), 1)
    };
    val.parse::<u64>()
        .ok()
        .and_then(|v| v.checked_mul(mul))
        .filter(|&v| v > 0 && v <= 604800)
        .map(Duration::from_secs)
        .ok_or("Use off, 30s, 10m or 1h".into())
}
fn budget(s: &str) -> Result<u64, String> {
    let s = s.trim().to_uppercase();
    let (v, m) = if let Some(x) = s.strip_suffix('G') {
        (x, 1 << 30)
    } else if let Some(x) = s.strip_suffix('M') {
        (x, 1 << 20)
    } else {
        (s.as_str(), 1)
    };
    v.parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(m))
        .filter(|v| *v >= 1 << 30)
        .ok_or("Specify a memory budget such as 44G".into())
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub key: String,
    pub label: String,
    pub id: String,
    pub model: PathBuf,
    pub draft: Option<PathBuf>,
    pub vision: Option<PathBuf>,
}
pub fn home() -> Result<PathBuf> {
    Ok(env::current_exe()?
        .parent()
        .context("Executable directory unavailable")?
        .into())
}
pub fn key_path() -> Result<PathBuf> {
    if let Some(path) = env::var_os("SPLASH_API_KEY_FILE").filter(|p| !p.is_empty()) {
        return Ok(path.into());
    }
    #[cfg(windows)]
    let base = PathBuf::from(env::var_os("APPDATA").context("APPDATA is not set")?);
    #[cfg(not(windows))]
    let base = env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| {
            env::var_os("HOME")
                .map(PathBuf::from)
                .filter(|p| p.is_absolute())
                .map(|p| p.join(".config"))
        })
        .context("Set HOME, XDG_CONFIG_HOME or SPLASH_API_KEY_FILE")?;
    Ok(base.join("RUST-SPLASH/api-key.txt"))
}
pub fn secret(path: &Path) -> Result<String> {
    let key = fs::read_to_string(path)
        .with_context(|| format!("Cannot read API key file {}", path.display()))?;
    let key = key.trim_start_matches('\u{feff}').trim();
    ensure!(
        !key.is_empty() && key.bytes().all(|c| (33..=126).contains(&c)),
        "The API key must be one nonempty line of printable ASCII without spaces"
    );
    Ok(key.into())
}
fn check_gguf(path: &Path) -> Result<()> {
    let mut fd = fs::File::open(path).with_context(|| format!("Cannot read {}", path.display()))?;
    let mut head = [0; 8];
    fd.read_exact(&mut head)?;
    ensure!(
        &head[..4] == b"GGUF"
            && [2, 3].contains(&u32::from_le_bytes(head[4..8].try_into()?))
            && fd.metadata()?.len() > 1024,
        "Invalid GGUF file {}",
        path.display()
    );
    Ok(())
}
fn check_draft(dir: &Path, strict_tree: bool) -> Result<()> {
    let cfg = dir.join("config.json");
    let config: Value = serde_json::from_slice(
        &fs::read(&cfg).with_context(|| format!("Missing {}", cfg.display()))?,
    )
    .with_context(|| format!("Invalid draft configuration {}", cfg.display()))?;
    let draft = &config["dflash_config"];
    // Defaults apply only to absent fields. A malformed value must not pass
    // doctor as an eight-slot checkpoint and fail later during model loading.
    let number =
        |value: Option<&Value>, default: u64| value.map_or(default, |v| v.as_u64().unwrap_or(0));
    let block = number(
        draft.get("block_size").or_else(|| config.get("block_size")),
        8,
    );
    let top_k = number(draft.get("selector_top_k"), 16);
    ensure!(
        draft["selector_rank"]
            .as_u64()
            .is_some_and(|n| (1..=1024).contains(&n))
            && (1..=32).contains(&top_k)
            && (2..=16).contains(&block),
        "Unsupported DFlash2 configuration {}",
        cfg.display()
    );
    ensure!(
        !strict_tree || (block >= 8 && top_k >= 2),
        "Tree-DFlash2 requires block_size >= 8 and selector_top_k >= 2. Found {block} and {top_k}"
    );

    // Match the native safetensors loader's index-first resolution.
    let index = dir.join("model.safetensors.index.json");
    let mut files = std::collections::BTreeSet::new();
    if index.is_file() {
        let j: Value = serde_json::from_slice(&fs::read(&index)?)
            .with_context(|| format!("Invalid DFlash2 index {}", index.display()))?;
        let map = j["weight_map"]
            .as_object()
            .filter(|m| !m.is_empty())
            .context("DFlash2 index requires a nonempty weight_map")?;
        for entry in map.values() {
            let path = Path::new(entry.as_str().context("Invalid DFlash2 shard path")?);
            ensure!(
                path.extension().is_some_and(|ext| ext == "safetensors")
                    && path.components().all(|c| matches!(
                        c,
                        std::path::Component::Normal(_) | std::path::Component::CurDir
                    )),
                "Invalid DFlash2 shard path {}",
                path.display()
            );
            files.insert(dir.join(path));
        }
    } else {
        files.insert(dir.join("model.safetensors"));
    }
    for file in files {
        let mut reader = fs::File::open(&file)
            .with_context(|| format!("Cannot open DFlash2 weights {}", file.display()))?;
        let meta = reader.metadata()?;
        let mut prefix = [0; 9];
        reader
            .read_exact(&mut prefix)
            .with_context(|| format!("Incomplete DFlash2 weights {}", file.display()))?;
        let header = u64::from_le_bytes(prefix[..8].try_into().unwrap());
        ensure!(
            meta.is_file()
                && prefix[8] == b'{'
                && (2..=meta.len().saturating_sub(8)).contains(&header),
            "Invalid DFlash2 weights {}",
            file.display()
        );
    }
    Ok(())
}
impl Model {
    /// Keep headroom beyond the observed allocation deltas on this machine.
    /// They apply to the six packaged 512K configurations only.
    pub fn min_free_mib(&self, s: &Serve) -> Option<u64> {
        if s.max_context != DEFAULT_CTX
            || s.language_only
            || s.max_memory.is_some()
            || s.model_dir.is_some()
            || s.mmproj.is_some()
            || s.draft_model.is_some()
        {
            return None;
        }
        let bundled: Vec<Model> =
            serde_json::from_str(include_str!("../config/models.example.json")).ok()?;
        let found = bundled
            .iter()
            .find(|m| m.model == self.model && m.vision == self.vision && m.draft == self.draft)?;
        let base = if found.key == "8" { 27_500 } else { 42_500 };
        let extra = match s.prefill_chunk {
            8193.. => 2200,
            4097.. => 1200,
            2049.. => 600,
            _ => 0,
        };
        Some(base + extra + if s.gpu_embed { 550 } else { 0 })
    }
    // Fixed per-engine at load. A model switch re-reads the actual free VRAM.
    pub fn prefill_chunk(&self, s: &Serve, free_mib: Option<u64>) -> u32 {
        if s.prefill_chunk != 0 {
            return s.prefill_chunk;
        }
        if s.host_ple {
            return 0;
        }
        let (Some(free), Some(floor)) = (free_mib, self.min_free_mib(s)) else {
            return 0;
        };
        match free.saturating_sub(floor) {
            3500.. if floor > 40_000 => 16384,
            2000.. => 8192,
            800.. => 4096,
            _ => 0,
        }
    }
    pub fn verify(&self, mode: Drafter) -> Result<()> {
        if self.model.is_dir() {
            ensure!(
                self.model.join("config.json").is_file(),
                "Missing model configuration"
            );
        } else {
            check_gguf(&self.model)?;
            let name = self.model.file_name().unwrap_or_default().to_string_lossy();
            if let Some((prefix, tail)) = name.rsplit_once("-00001-of-") {
                let total = tail.trim_end_matches(".gguf").parse::<u32>()?;
                ensure!((1..=1024).contains(&total), "Invalid shard count");
                for i in 2..=total {
                    check_gguf(
                        &self
                            .model
                            .with_file_name(format!("{prefix}-{i:05}-of-{total:05}.gguf")),
                    )?;
                }
            }
        }
        if let Some(file) = &self.vision {
            check_gguf(file)?;
        }
        if let Some(dir) = &self.draft {
            check_draft(dir, mode == Drafter::TreeDflash2)?;
        } else {
            ensure!(
                mode != Drafter::TreeDflash2,
                "Tree-DFlash2 requires --draft-model or a draft directory in the model catalog"
            );
        }
        Ok(())
    }
    pub fn matches(&self, id: &str) -> bool {
        self.id == id || self.key == id
    }
    pub fn card(&self, ctx: u32) -> Value {
        let video = self.vision.is_some() && crate::video::ready();
        let mut modalities = if video {
            vec!["text", "image", "video"]
        } else if self.vision.is_some() {
            vec!["text", "image"]
        } else {
            vec!["text"]
        };
        if crate::audio::installed() {
            modalities.push("audio");
        }
        json!({"id":self.id,"object":"model","owned_by":if cfg!(windows){"splash-windows"}else{"rust-splash"},"created":0,"max_model_len":ctx,
            "context_length":ctx,"input_modalities":modalities,"audio":crate::audio::capabilities(),
            "reasoning":{"thinks":true,"default":"high","efforts":["low","high","xhigh"]},
            "video":{"enabled":video,"local_asr":false,"direct_audio":video && crate::audio::installed(),"temporal_patch":2,"max_video_tokens":crate::video::MAX_TOKENS,
                "live":video,"continuous":video,"max_windows":crate::video::MAX_WINDOWS,
                "max_window_seconds":crate::video::WINDOW_LIMIT,"window_tokens":crate::video::WINDOW_TOKENS},
            "limits":{"video_bytes":if video{crate::video::MAX_BYTES}else{0},"videos":if video{crate::video::MAX_FILES}else{0},"request_bytes":33554432,"images":16,"image_bytes":16777216,"image_source_pixels":67108864,"pdf_bytes":0,"pdf_pages":0}})
    }
    pub fn native_config(&self, s: &Serve, free_mib: Option<u64>) -> Value {
        let tree = self.draft.is_some() && !s.linear && matches!(s.draft_len, 0 | 7);
        let seppia_tree = tree && s.use_seppia_tree();
        json!({"id":self.id,"model":self.model,"vision":self.vision,"draft":self.draft,"lora":s.lora,
            "context":s.max_context,"budget":s.max_memory.unwrap_or(0),"chunk":self.prefill_chunk(s,free_mib),
            "embed_host":!s.gpu_embed,"tree":tree,"mapped":!s.host_ple,
            "draft_len":if seppia_tree {7} else {s.draft_len},
            "seppia_tree":seppia_tree,"require_tree":s.drafter==Drafter::TreeDflash2,
            "tree_temp":s.tree_temp,"decay":s.decay,"width":s.width,
            "compact_draft":!s.no_draft_q4,
            "suffix":s.suffix,"current_budget":!s.lagged_budget,"budget_scale":s.budget_scale,"step_table":s.step_table,
            "calibration":tree && !seppia_tree && !s.no_calibration && s.width>1,
            "min_rows":s.min_rows.unwrap_or(4)})
    }
}
pub fn catalog(path: Option<&Path>) -> Result<Vec<Model>> {
    let default = home()?.join("models.json");
    let path = path.unwrap_or(&default);
    let models: Vec<Model> = if path.is_file() {
        serde_json::from_slice(&fs::read(path)?)?
    } else if path == default {
        serde_json::from_str(include_str!("../config/models.example.json"))?
    } else {
        bail!("File not found at {}", path.display())
    };
    ensure!(!models.is_empty(), "No models configured");
    let mut ids = std::collections::HashSet::new();
    for m in &models {
        for id in [&m.id, &m.key] {
            ensure!(
                !id.trim().is_empty() && ids.insert(id.clone()),
                "Invalid or duplicate model ID or number"
            );
        }
    }
    Ok(models)
}
pub fn configure(models: &mut Vec<Model>, s: &Serve) -> Result<usize> {
    ensure!(
        s.drafter != Drafter::TreeDflash2 || (s.use_seppia_tree() && !s.host_ple),
        "--drafter tree-dflash2 requires 7 draft tokens, width >= 2, mapped PLE and default budget settings. Remove conflicting options or use --drafter auto"
    );
    ensure!(
        (0.1..=3.0).contains(&s.budget_scale)
            && s.tree_temp.is_finite()
            && (0.1..=5.).contains(&s.tree_temp)
            && (0.01..=1.0).contains(&s.decay),
        "Invalid verification tree parameters"
    );
    if let Some(path) = &s.model_dir {
        *models = vec![Model {
            key: "local".into(),
            id: s.model.clone(),
            label: s.model.clone(),
            model: path.canonicalize()?,
            vision: s.mmproj.clone(),
            draft: s.draft_model.clone(),
        }];
    }
    let i = models
        .iter()
        .position(|m| m.matches(&s.model))
        .context("Unknown model. Run splash list to see available models.")?;
    if let Some(path) = &s.mmproj {
        models[i].vision = Some(path.clone());
    }
    if let Some(path) = &s.draft_model {
        models[i].draft = Some(path.clone());
    }
    for m in models.iter_mut() {
        if s.language_only {
            m.vision = None;
        }
        if s.no_draft {
            m.draft = None;
        }
    }
    if let Some(path) = &s.lora {
        check_gguf(path)?;
        ensure!(
            models.len() == 1,
            "Use --model-dir to specify a single base model when using LoRA"
        );
    }
    models[i].verify(s.drafter)?;
    Ok(i)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn serve(args: &[&str]) -> Box<Serve> {
        let Some(Action::Serve(s)) =
            Cli::parse_from(["splash", "serve"].into_iter().chain(args.iter().copied())).command
        else {
            unreachable!()
        };
        s
    }
    #[test]
    fn tree_defaults_and_legacy_controls() {
        let mut models: Vec<Model> =
            serde_json::from_str(include_str!("../config/models.example.json")).unwrap();
        let auto = serve(&[]);
        for model in &models {
            let v = model.native_config(&auto, None);
            assert_eq!(v["draft_len"], 7);
            assert!(v["tree"] == true && v["seppia_tree"] == true && v["calibration"] == false);
        }
        let explicit = serve(&[
            "--drafter",
            "Tree-DFlash2",
            "--draft-tokens",
            "7",
            "--drafter-path",
            "weights",
        ]);
        assert_eq!(explicit.draft_model.as_deref(), Some(Path::new("weights")));
        assert!(explicit.use_seppia_tree());
        assert!(serve(&["--drafter", "dflash2", "--suffix"]).use_seppia_tree());
        let legacy = serve(&["--drafter", "splash", "--draft-tokens", "7"]);
        let cfg = models[0].native_config(&legacy, None);
        assert!(cfg["calibration"] == true && cfg["seppia_tree"] == false);
        for args in [
            &["--drafter", "splash"][..],
            &["--step-table"],
            &["--min-rows", "4"],
            &["--lagged-budget"],
            &["--budget-scale", "1.2"],
            &["--width", "1"],
            &["--no-calibration"],
            &["--linear"],
            &["--draft-len", "6"],
        ] {
            let cfg = models[0].native_config(&serve(args), None);
            assert_eq!(cfg["seppia_tree"], false, "{args:?}");
        }
        for args in [
            &["--linear"][..],
            &["--no-draft"],
            &["--draft-len", "4"],
            &["--step-table"],
            &["--host-ple"],
        ] {
            let strict = serve(&[&["--drafter", "tree-dflash2"][..], args].concat());
            let err = configure(&mut models, &strict).unwrap_err();
            assert!(err.to_string().contains("tree-dflash2"));
        }
    }
    #[test]
    fn draft_checkpoints_and_index_precedence() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        let config = |block| {
            fs::write(
                p.join("config.json"),
                json!({
                    "dflash_config":{"block_size":block,"selector_rank":256,"selector_top_k":32}
                })
                .to_string(),
            )
            .unwrap()
        };
        config(4);
        let mut weights = 64_u64.to_le_bytes().to_vec();
        weights.extend_from_slice(br#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#);
        weights.resize(72, b' ');
        weights.push(1);
        fs::write(p.join("model.safetensors"), &weights).unwrap();
        check_draft(p, false).unwrap();
        assert!(check_draft(p, true).is_err());
        config(8);
        check_draft(p, true).unwrap();
        for invalid in [json!(0), json!(33), json!("16"), Value::Null] {
            let cfg = json!({"dflash_config":{"selector_rank":256,"selector_top_k":invalid}});
            fs::write(p.join("config.json"), cfg.to_string()).unwrap();
            assert!(check_draft(p, false).is_err());
        }
        config(16);
        check_draft(p, true).unwrap();
        let index = |shard| {
            fs::write(
                p.join("model.safetensors.index.json"),
                json!({"weight_map":{"fc.weight":shard,"other":"a.safetensors"}}).to_string(),
            )
            .unwrap()
        };
        index("b.safetensors");
        fs::write(p.join("a.safetensors"), &weights).unwrap();
        assert!(check_draft(p, true).is_err());
        fs::write(p.join("b.safetensors"), &weights[..32]).unwrap();
        assert!(check_draft(p, true).is_err());
        fs::write(p.join("b.safetensors"), &weights).unwrap();
        check_draft(p, true).unwrap();
        index("../b.safetensors");
        assert!(check_draft(p, true).is_err());
    }
    #[test]
    fn capacities() {
        assert_eq!(context("512K").unwrap(), DEFAULT_CTX);
        assert!(context("999999999K").is_err());
        assert!(context("0").is_err());
        assert_eq!(budget("44G").unwrap(), 44u64 << 30);
    }
    #[test]
    fn timeout() {
        assert_eq!(duration("10m").unwrap().as_secs(), 600);
        assert!(duration("-2").is_err());
        assert_eq!(duration("off").unwrap(), Duration::ZERO);
    }
    #[test]
    fn model_free_gpu_check_and_memory_options() {
        assert!(matches!(
            Cli::parse_from(["splash", "gpu"]).command,
            Some(Action::Gpu)
        ));
        assert!(
            Cli::try_parse_from(["splash", "serve", "--no-draft", "--draft-model", "draft"])
                .is_err()
        );
        let Some(Action::Serve(s)) = Cli::parse_from([
            "splash",
            "serve",
            "--language-only",
            "--no-draft",
            "--max-context",
            "8K",
            "--max-memory",
            "6G",
            "--prefill-chunk",
            "512",
        ])
        .command
        else {
            unreachable!()
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let mut header = [0u8; 2048];
        header[..8].copy_from_slice(b"GGUF\x03\0\0\0");
        std::fs::write(&path, header).unwrap();
        let mut models = vec![Model {
            key: "1".into(),
            id: "test".into(),
            label: "one".into(),
            model: path.clone(),
            vision: Some(dir.path().join("missing")),
            draft: Some(dir.path().join("absent")),
        }];
        let mut other = models[0].clone();
        other.key = "2".into();
        other.id = "test-b".into();
        models.push(other);
        configure(&mut models, &s).unwrap();
        for model in &models {
            let cfg = model.native_config(&s, Some(7200));
            assert!(cfg["draft"].is_null() && cfg["vision"].is_null());
            assert_eq!(cfg["budget"], 6_u64 << 30);
            assert_eq!(cfg["context"], 8192);
            assert_eq!(cfg["chunk"], 512);
        }
        let Some(Action::Serve(normal)) = Cli::parse_from(["splash", "serve"]).command else {
            unreachable!()
        };
        assert!(!normal.no_draft && !normal.language_only && normal.max_context == DEFAULT_CTX);
    }
    #[test]
    fn windows_prefill_selection() {
        let Some(Action::Serve(mut s)) = Cli::parse_from(["splash", "serve"]).command else {
            unreachable!()
        };
        let models: Vec<Model> =
            serde_json::from_str(include_str!("../config/models.example.json")).unwrap();
        assert_eq!(models[0].prefill_chunk(&s, Some(47_000)), 16_384);
        assert_eq!(models[0].prefill_chunk(&s, Some(44_500)), 8_192);
        assert_eq!(models[4].prefill_chunk(&s, Some(47_000)), 8_192);
        assert_eq!(models[0].prefill_chunk(&s, None), 0);
        s.prefill_chunk = 2048;
        assert_eq!(models[0].prefill_chunk(&s, Some(47_000)), 2048);
    }
    #[test]
    fn inventory() {
        let m: Vec<Model> =
            serde_json::from_str(include_str!("../config/models.example.json")).unwrap();
        assert_eq!(
            m.iter().map(|m| m.key.as_str()).collect::<String>(),
            "126789"
        );
        assert!(m.iter().all(|m| m.vision.is_some() && m.draft.is_some()));
    }
}
