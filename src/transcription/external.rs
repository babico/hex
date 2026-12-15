//! Experimental local external speech runtime. No shell or implicit downloads.
use std::ffi::OsString;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use color_eyre::eyre::{Result, bail, eyre, WrapErr};
use serde::{Deserialize, Serialize};
pub(crate) mod install;
mod worker;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ExternalModelId {
    BalbalManas,
    BalbalV2,
    MihuV2,
    DuyuSmall,
    Kulak,
    SedaV2,
    SedaTiny,
    TurkMed,
    TurkSpeak,
}
impl ExternalModelId {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BalbalManas => "balbal-manas",
            Self::BalbalV2 => "balbal-v2",
            Self::MihuV2 => "mihu-v2",
            Self::DuyuSmall => "duyu-small",
            Self::Kulak => "ufakzeka-kulak",
            Self::SedaV2 => "seda-v2",
            Self::SedaTiny => "seda-tiny",
            Self::TurkMed => "turkmedstt",
            Self::TurkSpeak => "turkspeak-itu",
        }
    }
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "balbal-manas" => Some(Self::BalbalManas),
            "balbal-v2" => Some(Self::BalbalV2),
            "mihu-v2" => Some(Self::MihuV2),
            "duyu-small" => Some(Self::DuyuSmall),
            "ufakzeka-kulak" => Some(Self::Kulak),
            "seda-v2" => Some(Self::SedaV2),
            "seda-tiny" => Some(Self::SedaTiny),
            "turkmedstt" => Some(Self::TurkMed),
            "turkspeak-itu" => Some(Self::TurkSpeak),
            _ => None,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Registration {
    executable: PathBuf,
    args: Vec<String>,
    python: bool,
    #[serde(default)]
    managed_weights: Option<PathBuf>,
}

pub fn registration_path(id: ExternalModelId) -> Result<PathBuf> {
    Ok(super::models::models_dir()?.join("external").join(format!("{}.json", id.as_str())))
}

/// A managed model's weights outlive an app version. Windows installs each
/// update under versions/VERSION, so the old worker path must not be the source
/// of truth once a newer signed/bundled worker is available.
fn refresh_managed_executable(registration: &mut Registration, worker: Option<PathBuf>) {
    if registration.managed_weights.is_some() {
        if let Some(path) = worker.filter(|path| path.is_absolute() && path.is_file()) {
            registration.executable = path;
        }
    }
}

fn registration_record(id: ExternalModelId) -> Result<Registration> {
    let bytes = fs::read(registration_path(id)?)
        .wrap_err_with(|| format!("Register {} first: hex turkish-stt register-python {} /absolute/path/to/python", id.as_str(), id.as_str()))?;
    Ok(serde_json::from_slice(&bytes)?)
}

fn read_registration(id: ExternalModelId) -> Result<Registration> {
    let mut config = registration_record(id)?;
    if config.managed_weights.is_some() {
        // Supports both in-place updates and versioned installers. Do not
        // reinterpret manually registered commands or Python venv symlinks.
        refresh_managed_executable(&mut config, install::worker().ok());
    }
    if !config.executable.is_absolute() || !config.executable.is_file() {
        bail!("External STT executable is missing or is not an absolute file path");
    }
    Ok(config)
}

/// Distinguish Hex-managed weights from user-owned executables. The latter
/// must never be silently overwritten by the built-in downloader.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RegistrationSource {
    Missing,
    Managed,
    Manual,
}

pub(crate) fn registration_source(id: ExternalModelId) -> Result<RegistrationSource> {
    let bytes = match fs::read(registration_path(id)?) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(RegistrationSource::Missing);
        }
        Err(error) => return Err(error.into()),
    };
    let record: Registration = serde_json::from_slice(&bytes)
        .wrap_err_with(|| format!("Invalid {} registration; unregister it before reinstalling", id.as_str()))?;
    Ok(if record.managed_weights.is_some() {
        RegistrationSource::Managed
    } else {
        RegistrationSource::Manual
    })
}

pub fn registered(id: ExternalModelId) -> bool { read_registration(id).is_ok() }

pub fn register(id: ExternalModelId, executable: &Path, args: Vec<String>, python: bool) -> Result<()> {
    // Preserve virtualenv interpreter symlinks; resolving them loses the venv.
    let executable = std::path::absolute(executable)?;
    if !executable.is_file() { bail!("Expected an executable file"); }
    let path = registration_path(id)?;
    fs::create_dir_all(path.parent().ok_or_else(|| eyre!("Missing model directory"))?)?;
    super::models::write_json_atomically(&path, &Registration { executable, args, python, managed_weights: None })
}

pub(super) fn register_managed(id: ExternalModelId, executable: &Path, dir: &Path) -> Result<()> {
    let weights = dir.to_str().ok_or_else(|| eyre!("Model folder must be UTF-8"))?;
    super::models::write_json_atomically(&registration_path(id)?, &Registration { executable: executable.to_path_buf(), args: vec!["--weights".into(), weights.into()], python: false, managed_weights: Some(dir.to_path_buf()) })
}
pub fn verify_registration(id: ExternalModelId, canceled: &std::sync::atomic::AtomicBool) -> Result<PathBuf> {
    let config = read_registration(id)?;
    if let Some(dir) = &config.managed_weights { install::verify(dir, Some(canceled))?; }
    registration_path(id)
}
/// Remove a registered model. Managed weights are deleted only when their
/// revision directory is verified to be owned by Hex; user-provided
/// executables, virtualenvs and manual weights are never deleted.
pub fn remove(id: ExternalModelId) -> Result<()> {
    let registration = registration_path(id)?;
    if !registration.is_file() {
        // The download may have been canceled before a receipt/registration
        // existed, leaving partial ONNX files consuming disk space.
        return install::remove_managed_revisions(id);
    }
    // Deletion must still work if a previous app update removed the worker
    // executable, or a manually registered Python environment was deleted.
    // Runtime validation belongs to read_registration, not cleanup.
    let config = registration_record(id)?;
    if let Some(dir) = &config.managed_weights {
        install::remove_managed(id, dir)?;
        install::remove_managed_revisions(id)?;
    }
    // Never delete data from a manually registered runtime or virtualenv.
    unregister(id)
}

pub fn unregister(id: ExternalModelId) -> Result<()> {
    match fs::remove_file(registration_path(id)?) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

pub fn cli(args: &[OsString]) -> Result<bool> {
    let action = args.first().and_then(|a| a.to_str()).unwrap_or("");
    if !matches!(action, "register" | "register-python" | "unregister" | "remove" | "accept-license") { return Ok(false); }
    let id = args.get(1).and_then(|a| a.to_str()).and_then(ExternalModelId::parse)
        .ok_or_else(|| eyre!("Unknown model; run hex turkish-stt list"))?;
    if action == "accept-license" {
        if args.len() != 2 { bail!("Usage: hex turkish-stt accept-license MODEL"); }
        install::accept_license(id)?;
        return Ok(true);
    }
    if action == "remove" {
        if args.len() != 2 { bail!("Usage: hex turkish-stt remove MODEL"); }
        remove(id)?;
        println!("Removed {} from Hex.", id.as_str());
        return Ok(true);
    }
    if action == "unregister" {
        if args.len() != 2 { bail!("Usage: hex turkish-stt unregister MODEL"); }
        unregister(id)?;
        return Ok(true);
    }
    let executable = args.get(2).ok_or_else(|| eyre!("Expected executable path"))?;
    let extra = args[3..].iter().map(|a| a.to_str().map(str::to_owned)
        .ok_or_else(|| eyre!("Backend arguments must be UTF-8"))).collect::<Result<Vec<_>>>()?;
    if action == "register-python" && !extra.is_empty() { bail!("Unexpected Python arguments"); }
    register(id, Path::new(executable), extra, action == "register-python")?;
    println!("Registered {}; use hex turkish-stt transcribe-wav {} FILE.", id.as_str(), id.as_str());
    Ok(true)
}

/// Stage-one CLI: access the external runtime without changing the active
/// upstream model selection or requiring the GUI to start.
pub(crate) fn try_cli() -> Option<Result<()>> {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    if args.first().and_then(|arg| arg.to_str()) != Some("turkish-stt") {
        return None;
    }
    Some(standalone_cli(&args[1..]))
}

fn standalone_cli(args: &[OsString]) -> Result<()> {
    let action = args.first().and_then(|arg| arg.to_str()).unwrap_or("help");
    if matches!(action, "help" | "--help" | "-h") {
        println!("hex turkish-stt list | check MODEL | install-native MODEL | transcribe-wav MODEL FILE | register MODEL EXECUTABLE [ARGS...] | register-python MODEL PYTHON | unregister MODEL | remove MODEL | accept-license MODEL");
        return Ok(());
    }
    if action == "list" {
        if args.len() != 1 { bail!("Usage: hex turkish-stt list"); }
        let registry: serde_json::Value = serde_json::from_str(include_str!("../../extras/turkish-stt/models.json"))?;
        let entries = registry["models"].as_array().ok_or_else(|| eyre!("Invalid model registry"))?;
        for entry in entries {
            let id = entry["id"].as_str().and_then(ExternalModelId::parse)
                .ok_or_else(|| eyre!("Invalid external model ID"))?;
            println!("{}\t{}\t{}", id.as_str(), if install::supported(id) { "native" } else { "vendor" }, if registered(id) { "registered" } else { "not registered" });
        }
        return Ok(());
    }
    if matches!(action, "check" | "install-native" | "transcribe-wav") {
        let id = args.get(1).and_then(|arg| arg.to_str()).and_then(ExternalModelId::parse)
            .ok_or_else(|| eyre!("Unknown external STT model; run hex turkish-stt list"))?;
        let canceled = std::sync::atomic::AtomicBool::new(false);
        match action {
            "check" => {
                if args.len() != 2 { bail!("Usage: hex turkish-stt check MODEL"); }
                verify_registration(id, &canceled)?;
                println!("{}: registration verified", id.as_str());
            }
            "install-native" => {
                if args.len() != 2 { bail!("Usage: hex turkish-stt install-native MODEL"); }
                if !install::supported(id) { bail!("This model requires a vendor runtime"); }
                match registration_source(id)? {
                    RegistrationSource::Manual => bail!("Refusing to replace a manually registered runtime"),
                    RegistrationSource::Managed if verify_registration(id, &canceled).is_ok() => {
                        println!("{}: already installed and verified", id.as_str());
                        return Ok(());
                    }
                    _ => {}
                }
                let downloaded = std::sync::atomic::AtomicU64::new(0);
                let stage = std::sync::atomic::AtomicU8::new(0);
                install::install(id, &canceled, &downloaded, &stage)?;
                println!("{}: installed and verified", id.as_str());
            }
            "transcribe-wav" => {
                if args.len() != 3 { bail!("Usage: hex turkish-stt transcribe-wav MODEL FILE"); }
                let samples = read_pcm16_wav(Path::new(&args[2]))?;
                let runner = ExternalRunner::load(id, "tr")?;
                println!("{}", runner.transcribe(&samples)?);
            }
            _ => unreachable!(),
        }
        return Ok(());
    }
    if !cli(args)? { bail!("Unknown Turkish STT command; run hex turkish-stt --help"); }
    Ok(())
}

fn read_pcm16_wav(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    if spec.channels != 1 || spec.sample_rate != 16_000 || spec.bits_per_sample != 16
        || spec.sample_format != hound::SampleFormat::Int {
        bail!("Expected a 16 kHz mono PCM16 WAV");
    }
    if reader.duration() == 0 || reader.duration() > 16_000 * 600 {
        bail!("Expected a nonempty WAV of at most ten minutes");
    }
    let mut samples = Vec::with_capacity(reader.duration() as usize);
    for sample in reader.samples::<i16>() {
        samples.push(f32::from(sample?) / 32768.0);
    }
    Ok(samples)
}

/// Vendor Python and legacy WAV workers can be markedly slower than native
/// PCM inference on a low-power CPU. Keep them bounded, but do not fail a
/// ten-minute clip after the same two minutes allowed for a short recording.
fn wav_clip_timeout(samples: usize) -> Duration {
    let audio_seconds = (samples as u64).div_ceil(16_000);
    Duration::from_secs((120_u64 + audio_seconds.saturating_mul(4)).min(2_700))
}

pub struct ExternalRunner {
    language: String,
    id: ExternalModelId,
    config: Registration,
    worker: std::sync::Mutex<Option<worker::Worker>>,
}

struct Scratch(PathBuf);
impl Scratch {
    fn create() -> Result<Self> {
        let base = super::models::models_dir()?.join("external");
        fs::create_dir_all(&base)?;
        let mut nonce = [0_u8; 16];
        getrandom::fill(&mut nonce).map_err(|e| eyre!("Could not generate scratch directory name: {e}"))?;
        let name = nonce.iter().map(|n| format!("{n:02x}")).collect::<String>();
        let path = base.join(format!("clip-{name}"));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        { use std::os::unix::fs::DirBuilderExt; builder.mode(0o700); }
        builder.create(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Scratch {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

pub struct ExternalStream<'a> {
    parent: &'a ExternalRunner,
    cancel: transcribe_cpp::CancelToken,
    partial: String,
    complete: bool,
}
impl ExternalStream<'_> {
    pub fn feed(&mut self, samples: &[f32]) -> Result<()> {
        for chunk in samples.chunks(4096) {
            if self.cancel.is_cancelled() { bail!("Live transcription canceled"); }
            let mut guard = self.parent.worker.lock().map_err(|_| eyre!("External STT lock poisoned"))?;
            let answer = guard.as_mut().ok_or_else(|| eyre!("External STT worker disappeared"))?.feed_live(chunk, &self.cancel);
            if answer.is_err() { *guard = None; }
            self.partial = answer?;
        }
        Ok(())
    }
    pub fn finish(&mut self) -> Result<String> {
        let mut guard = self.parent.worker.lock().map_err(|_| eyre!("External STT lock poisoned"))?;
        let answer = guard.as_mut().ok_or_else(|| eyre!("External STT worker disappeared"))?.end_live(&self.cancel);
        if answer.is_err() { *guard = None; }
        self.complete = true;
        answer
    }
    pub fn partial(&self) -> &str { &self.partial }
}
impl Drop for ExternalStream<'_> {
    fn drop(&mut self) {
        // Incomplete streams are never shared with the next recording.
        if !self.complete && let Ok(mut guard) = self.parent.worker.lock() { *guard = None; }
    }
}

impl ExternalRunner {
    pub fn can_stream(&self) -> bool {
        self.config.managed_weights.is_some()
            && matches!(self.id, ExternalModelId::SedaV2 | ExternalModelId::SedaTiny | ExternalModelId::MihuV2)
    }
    pub fn begin_stream(&self, cancel: &transcribe_cpp::CancelToken) -> Result<ExternalStream<'_>> {
        if !self.can_stream() { bail!("This external backend cannot stream"); }
        self.prewarm()?;
        let mut guard = self.worker.lock().map_err(|_| eyre!("External STT lock poisoned"))?;
        let started = guard.as_mut().ok_or_else(|| eyre!("External STT worker disappeared"))?.start_live(cancel);
        if started.is_err() { *guard = None; }
        started?;
        Ok(ExternalStream { parent: self, cancel: cancel.clone(), partial: String::new(), complete: false })
    }
    pub fn load(id: ExternalModelId, language: &str) -> Result<Self> {
        if language != "tr" && !(language == "en" && matches!(id, ExternalModelId::BalbalManas | ExternalModelId::DuyuSmall)) {
            bail!("Unsupported language for external STT model");
        }
        let config = read_registration(id)?;
        if let Some(dir) = &config.managed_weights { install::verify(dir, None)?; }
        Ok(Self { language: language.to_owned(), id, config, worker: std::sync::Mutex::new(None) })
    }

    pub fn prewarm(&self) -> Result<()> {
        self.prewarm_cancellable(None)
    }

    /// Used by Settings before committing a selection. Canceling a model
    /// switch terminates an in-progress vendor/native model initialization.
    pub fn prewarm_preparation(&self, canceled: &std::sync::atomic::AtomicBool) -> Result<()> {
        self.prewarm_cancellable(Some(canceled))
    }

    fn prewarm_cancellable(&self, canceled: Option<&std::sync::atomic::AtomicBool>) -> Result<()> {
        if canceled.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire)) {
            bail!("External STT model preparation canceled");
        }
        if self.config.managed_weights.is_none() && !self.config.python { return Ok(()); }
        let mut guard = self.worker.lock().map_err(|_| eyre!("External worker lock poisoned"))?;
        if guard.as_mut().is_some_and(worker::Worker::running) { return Ok(()); }
        *guard = None;
        *guard = Some(worker::Worker::spawn(&self.config, self.id, &self.language, canceled)?);
        Ok(())
    }

    pub fn transcribe(&self, samples: &[f32]) -> Result<String> {
        if samples.is_empty() { return Ok(String::new()); }
        if samples.len() > 16_000 * 600 { bail!("External STT clip exceeds ten minutes"); }
        if self.config.managed_weights.is_some() {
            self.prewarm()?;
            let mut guard = self.worker.lock().map_err(|_| eyre!("External worker lock poisoned"))?;
            let running = guard.as_mut().ok_or_else(|| eyre!("External worker missing"))?;
            if running.supports_pcm() {
                let result = running.request_pcm(samples);
                if result.is_err() { *guard = None; }
                return result;
            }
            // Older user-installed native bundles are still accepted via
            // the original path protocol; upgrades use direct PCM.
        }
        let scratch = Scratch::create()?;
        let wav = scratch.0.join("audio.wav");
        let response = scratch.0.join("result.json");
        let spec = hound::WavSpec { channels: 1, sample_rate: 16_000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut writer = hound::WavWriter::create(&wav, spec)?;
        for value in samples {
            let sample = if value.is_finite() { (*value * 32768.0).clamp(-32768.0, 32767.0) as i16 } else { 0 };
            writer.write_sample(sample)?;
        }
        writer.finalize()?;
        if self.config.managed_weights.is_some() || self.config.python {
            self.prewarm()?;
            let path = wav.to_str().ok_or_else(|| eyre!("Audio path must be UTF-8"))?;
            let mut guard = self.worker.lock().map_err(|_| eyre!("External worker lock poisoned"))?;
            let result = guard.as_mut().ok_or_else(|| eyre!("External worker missing"))?.request(path, wav_clip_timeout(samples.len()));
            if result.is_err() { *guard = None; }
            return result;
        }
        let mut command = Command::new(&self.config.executable);
        if self.config.python {
            command.arg("-c").arg(include_str!("../../extras/turkish-stt/stt.py"))
                .args(["transcribe", self.id.as_str()]).arg(&wav).arg("--offline")
                .env("HEX_TURKISH_STT_REGISTRY", include_str!("../../extras/turkish-stt/models.json"));
        } else {
            command.args(&self.config.args).args(["--model", self.id.as_str(), "--language", &self.language, "--wav"]).arg(&wav);
        }
        #[cfg(windows)]
        { use std::os::windows::process::CommandExt; command.creation_flags(0x08000000); }
        let mut child = command.stdin(Stdio::null()).stdout(Stdio::from(File::create(&response)?))
            .stderr(Stdio::null()).spawn().wrap_err("Could not launch registered STT backend")?;
        let deadline = Instant::now() + wav_clip_timeout(samples.len());
        let result: Result<_> = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Ok(status),
                Ok(None) if super::gguf_session::job_cancel().is_some_and(|token| token.is_cancelled()) => break Err(eyre!("External STT canceled")),
                Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(25)),
                Ok(None) => break Err(eyre!("External STT backend timed out")),
                Err(e) => break Err(e.into()),
            }
        };
        if result.is_err() { let _ = child.kill(); let _ = child.wait(); }
        if !result?.success() { bail!("External STT backend failed; test with hex turkish-stt transcribe"); }
        if fs::metadata(&response)?.len() > 4 * 1024 * 1024 { bail!("External STT response exceeds 4 MiB"); }
        let result: serde_json::Value = serde_json::from_slice(&fs::read(&response)?)?;
        Ok(result.get("text").and_then(serde_json::Value::as_str)
            .ok_or_else(|| eyre!("External backend must return a JSON text field"))?.trim().to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vendor_wav_timeout_scales_but_cannot_run_forever() {
        assert_eq!(wav_clip_timeout(16_000), Duration::from_secs(124));
        assert_eq!(wav_clip_timeout(16_000 * 600), Duration::from_secs(2_520));
        assert_eq!(wav_clip_timeout(usize::MAX), Duration::from_secs(2_700));
    }

    #[test]
    fn managed_registration_follows_app_upgrades_without_rebinding_user_commands() {
        let current = std::env::current_exe().unwrap();
        let stale = std::path::PathBuf::from("/removed-hex-version/hex-sherpa-worker");
        let mut managed = Registration {
            executable: stale.clone(),
            args: vec![],
            python: false,
            managed_weights: Some(std::env::temp_dir()),
        };
        refresh_managed_executable(&mut managed, Some(current.clone()));
        assert_eq!(managed.executable, current);

        let mut manually_registered = Registration {
            executable: stale.clone(),
            args: vec!["--weights".into(), "my-own-model".into()],
            python: false,
            managed_weights: None,
        };
        refresh_managed_executable(&mut manually_registered, Some(current));
        assert_eq!(manually_registered.executable, stale);
    }

    #[test]
    fn removing_stale_registrations_does_not_require_old_executables_or_weights() {
        struct Reset(std::path::PathBuf);
        impl Drop for Reset {
            fn drop(&mut self) {
                super::super::models::set_test_models_dir(None);
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let mut nonce = [0_u8; 8];
        getrandom::fill(&mut nonce).unwrap();
        let root = std::env::temp_dir().join(format!(
            "hex-stt-test-{:016x}", u64::from_le_bytes(nonce)
        ));
        std::fs::create_dir_all(&root).unwrap();
        super::super::models::set_test_models_dir(Some(root.clone()));
        let _reset = Reset(root.clone());

        for (id, managed_weights) in [
            (ExternalModelId::BalbalV2, None),
            (
                ExternalModelId::SedaTiny,
                Some(root.join("external/weights/seda-tiny").join("a".repeat(40))),
            ),
        ] {
            let record = Registration {
                executable: root.join("deleted-old-hex-worker"),
                args: vec![],
                python: false,
                managed_weights,
            };
            let path = registration_path(id).unwrap();
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, serde_json::to_vec(&record).unwrap()).unwrap();
            assert_eq!(
                registration_source(id).unwrap(),
                if record.managed_weights.is_some() {
                    RegistrationSource::Managed
                } else {
                    RegistrationSource::Manual
                }
            );
            assert!(!registered(id));
            remove(id).unwrap();
            assert!(!path.exists());
            assert_eq!(registration_source(id).unwrap(), RegistrationSource::Missing);
        }

        let orphan = root.join("external/weights/seda-tiny").join("b".repeat(40));
        std::fs::create_dir_all(&orphan).unwrap();
        std::fs::write(orphan.join("encoder.int8.onnx.partial"), b"unfinished download").unwrap();
        assert!(!registration_path(ExternalModelId::SedaTiny).unwrap().exists());
        remove(ExternalModelId::SedaTiny).unwrap();
        assert!(!orphan.exists(), "partial managed weights were not reclaimed");

        let damaged = registration_path(ExternalModelId::SedaTiny).unwrap();
        std::fs::write(&damaged, b"{not-json").unwrap();
        assert!(registration_source(ExternalModelId::SedaTiny).is_err());
        // Never treat malformed user settings as an absent registration:
        // doing so would unexpectedly replace a manually installed backend.
        std::fs::remove_file(damaged).unwrap();
    }

    #[test]
    fn stable_ids_match_the_embedded_manifest() {
        let registry: serde_json::Value = serde_json::from_str(include_str!("../../extras/turkish-stt/models.json")).unwrap();
        let entries = registry["models"].as_array().unwrap();
        let mut ids = std::collections::HashSet::new();
        for entry in entries {
            let wire = entry["id"].as_str().unwrap();
            let id = ExternalModelId::parse(wire).unwrap();
            assert_eq!(id.as_str(), wire);
            assert!(ids.insert(id));
            assert!(entry["languages"].as_array().unwrap().iter().any(|language| language.as_str() == Some("tr")));
        }
        assert_eq!(ids.len(), 9);
    }

    #[test]
    fn standalone_wav_reader_rejects_wrong_format_and_reads_turkish_paths() {
        let mut nonce = [0_u8; 8];
        getrandom::fill(&mut nonce).unwrap();
        let dir = Scratch(std::env::temp_dir().join(format!("hex-stt-wav-{:016x}", u64::from_le_bytes(nonce))));
        std::fs::create_dir(&dir.0).unwrap();
        let path = dir.0.join("Türkçe.wav");
        let spec = hound::WavSpec { channels: 1, sample_rate: 16_000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut writer = hound::WavWriter::create(&path, spec).unwrap();
        writer.write_sample(-32768_i16).unwrap();
        writer.write_sample(16384_i16).unwrap();
        writer.finalize().unwrap();
        assert_eq!(read_pcm16_wav(&path).unwrap(), vec![-1.0, 0.5]);
        let mut writer = hound::WavWriter::create(&path, hound::WavSpec { sample_rate: 8000, ..spec }).unwrap();
        writer.write_sample(0_i16).unwrap();
        writer.finalize().unwrap();
        assert!(read_pcm16_wav(&path).is_err());
    }
}
