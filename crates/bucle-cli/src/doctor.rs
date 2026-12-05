use anyhow::{Context, Result, ensure};
use bucle_tokens::Sampler;

const RELATIVE_LIMIT: f64 = 1e-4;

#[derive(Default)]
struct LogitComparison {
    max_error: f64,
    worst_row: usize,
    top1_matches: usize,
    rows: usize,
}

impl LogitComparison {
    fn compare(actual: &[Vec<f32>], reference: &[Vec<f32>]) -> Result<Self> {
        ensure!(
            actual.len() == reference.len() && !reference.is_empty(),
            "expected {} nonempty logit rows, got {}",
            reference.len(),
            actual.len()
        );
        let mut comparison = Self {
            rows: reference.len(),
            ..Self::default()
        };
        for (index, (actual, reference)) in actual.iter().zip(reference).enumerate() {
            let (error, top1_matches) = compare_row(actual, reference)
                .with_context(|| format!("logit row {index} (zero-based)"))?;
            if error > comparison.max_error {
                comparison.max_error = error;
                comparison.worst_row = index;
            }
            comparison.top1_matches += usize::from(top1_matches);
        }
        Ok(comparison)
    }

    fn passed(&self) -> bool {
        self.max_error <= RELATIVE_LIMIT && self.top1_matches == self.rows
    }

    fn details(&self) -> String {
        format!(
            "max relative L2 {:.8e} at row {} (limit {RELATIVE_LIMIT:.0e}), top-1 {}/{}",
            self.max_error, self.worst_row, self.top1_matches, self.rows,
        )
    }
}

fn compare_row(actual: &[f32], reference: &[f32]) -> Result<(f64, bool)> {
    ensure!(
        actual.len() == reference.len(),
        "expected {} logits, got {}",
        reference.len(),
        actual.len()
    );
    let top1_matches = Sampler::argmax(actual)? == Sampler::argmax(reference)?;
    let (error_squared, norm_squared) =
        actual
            .iter()
            .zip(reference)
            .fold((0.0, 0.0), |(error, norm), (&actual, &reference)| {
                let reference = f64::from(reference);
                let difference = f64::from(actual) - reference;
                (
                    error + difference * difference,
                    norm + reference * reference,
                )
            });
    Ok((
        error_squared.sqrt() / norm_squared.sqrt().max(1e-12),
        top1_matches,
    ))
}

#[derive(Default)]
struct Report {
    passed: usize,
    failed: usize,
}

impl Report {
    #[cfg(feature = "cuda")]
    fn record(&mut self, name: &str, result: Result<(bool, String)>, forced: bool) {
        let (passed, details) = match result {
            Ok(result) => result,
            Err(error) => (false, format!("{error:#}")),
        };
        eprintln!("{}", check_line(name, passed, &details, forced));
        self.passed += usize::from(passed && !forced);
        self.failed += usize::from(!passed || forced);
    }

    fn summary(&self) -> String {
        format!(
            "Doctor summary: {} passed, {} failed",
            self.passed, self.failed
        )
    }
}

fn check_line(name: &str, passed: bool, details: &str, forced: bool) -> String {
    let status = if passed && !forced { "pass" } else { "FAIL" };
    let suffix = if forced { " (forced failure)" } else { "" };
    format!("{status} {name}: {details}{suffix}")
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::{
        env::{self, consts},
        ffi::OsString,
        fs::{self, File, OpenOptions},
        io::{self, BufWriter, Write},
        path::{Path, PathBuf},
        process::Command,
        time::{SystemTime, UNIX_EPOCH},
    };

    use anyhow::bail;
    use bucle_engine::{
        Model,
        cuda::{AttentionFormat, CudaState, KvFormat, PrefillActivations},
    };
    use clap::{Args, ValueEnum};
    use cudarc::driver::{CudaContext, sys};

    use super::*;
    use crate::{Reserve, gpus, model_dense_bytes, plan, plan_memory, print_expert_pool};

    const PROMPT: [usize; 16] = [
        13225, 11, 2375, 0, 198, 47, 787, 4328, 13225, 11, 2375, 0, 198, 47, 787, 4328,
    ];
    const STEPS: usize = 8;
    const WORKER_FAILURE_BASE: i32 = 10;

    #[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
    enum Check {
        Logits,
        Decode,
    }

    #[derive(Args)]
    pub struct DoctorArgs {
        #[arg(help = "Local GGUF path or Hugging Face model reference")]
        model: OsString,
        #[arg(long, hide = true, value_enum, value_name = "CHECK")]
        force_fail: Option<Check>,
    }

    #[derive(Args)]
    pub struct WorkerArgs {
        model: PathBuf,
        reference: PathBuf,
        #[arg(long)]
        gpu_count: i32,
        #[arg(long)]
        cache_off: bool,
        #[arg(long, value_enum)]
        force_fail: Option<Check>,
    }

    pub fn doctor(args: &DoctorArgs) -> i32 {
        eprintln!(
            "Bucle {} | OS: {} ({})",
            env!("CARGO_PKG_VERSION"),
            consts::OS,
            consts::ARCH
        );
        eprintln!("CUDA toolkit target: 12.x");
        let mut report = Report::default();
        if let Err(error) = run(args, &mut report) {
            report.record("setup", Err(error), false);
        }
        eprintln!("{}", report.summary());
        i32::from(report.failed != 0)
    }

    fn run(args: &DoctorArgs, report: &mut Report) -> Result<()> {
        ensure!(
            unsafe { sys::is_culib_present() },
            "{}",
            gpus::NO_DRIVER_MESSAGE
        );
        let mut version = 0;
        unsafe { sys::cuDriverGetVersion(&mut version) }
            .result()
            .context("read NVIDIA CUDA driver version")?;
        eprintln!(
            "NVIDIA CUDA driver API: {}.{}",
            version / 1000,
            version % 1000 / 10
        );
        let probes = gpus::probe_all()?;
        gpus::ensure_devices(probes.len())?;
        gpus::report(probes);

        let model_path = plan::resolve_model(&args.model, false)?;
        eprintln!(
            "Model: {}",
            model_path
                .file_name()
                .context("missing model filename")?
                .to_string_lossy()
        );
        let model = Model::load(&model_path)?;
        eprintln!("Server memory plan (default K/V f16, automatic context):");
        if let Err(error) =
            model_dense_bytes(&model_path).and_then(|dense| server_plan(&model, dense))
        {
            report.record("server memory plan", Err(error), false);
        }

        eprintln!(
            "FP32 CPU reference: {} prompt tokens; CUDA checks use f32 K/V and prefill activations",
            PROMPT.len()
        );
        let reference = ReferenceFile::from_cpu(&model).context("compute FP32 CPU reference")?;
        let executable = env::current_exe().context("locate bucle executable")?;
        let visibility = env::var("CUDA_VISIBLE_DEVICES").ok();
        for gpu in probes {
            let selector = match &visibility {
                Some(mask) => mask
                    .split(',')
                    .map(str::trim)
                    .nth(gpu.ordinal)
                    .context("visible CUDA ordinal missing from CUDA_VISIBLE_DEVICES")?
                    .to_owned(),
                None => gpu.ordinal.to_string(),
            };
            run_scope(
                &executable,
                &model_path,
                &reference.0,
                Scope {
                    name: &format!("GPU {} ({})", gpu.ordinal, gpu.name),
                    selector: Some(&selector),
                    gpu_count: 1,
                    force_fail: args.force_fail.filter(|_| gpu.ordinal == 0),
                },
                report,
            );
        }
        run_scope(
            &executable,
            &model_path,
            &reference.0,
            Scope {
                name: "All visible GPUs",
                selector: None,
                gpu_count: probes.len(),
                force_fail: None,
            },
            report,
        );
        Ok(())
    }

    fn server_plan(model: &Model, dense: u64) -> Result<()> {
        let format = KvFormat::F16;
        let attention = AttentionFormat::default();
        let activations = PrefillActivations::default();
        let plan = plan_memory(
            model,
            dense,
            Reserve::default(),
            None,
            None,
            format,
            attention,
        )?;
        let state = plan.build(model, false, format, attention, activations)?;
        print_expert_pool(&state, model, attention, activations)
    }

    struct Scope<'a> {
        name: &'a str,
        selector: Option<&'a str>,
        gpu_count: usize,
        force_fail: Option<Check>,
    }

    fn run_scope(
        executable: &Path,
        model: &Path,
        reference: &Path,
        scope: Scope<'_>,
        report: &mut Report,
    ) {
        for cache_off in [true, false] {
            let cache = if cache_off { "off" } else { "on (default)" };
            eprintln!("{} | expert cache {cache}:", scope.name);
            let mut child = Command::new(executable);
            child
                .arg("doctor-worker")
                .arg("--gpu-count")
                .arg(scope.gpu_count.to_string());
            if let Some(selector) = scope.selector {
                child.env("CUDA_VISIBLE_DEVICES", selector);
            }
            if cache_off {
                child.arg("--cache-off");
                if let Some(check) = scope.force_fail {
                    child.arg("--force-fail").arg(check.name());
                }
            }
            child.arg("--").arg(model).arg(reference);
            match child.status() {
                Ok(status) => match status.code() {
                    Some(0) => report.passed += 2,
                    Some(code)
                        if (WORKER_FAILURE_BASE + 1..=WORKER_FAILURE_BASE + 2).contains(&code) =>
                    {
                        let failed = code - WORKER_FAILURE_BASE;
                        report.passed += 2 - failed as usize;
                        report.failed += failed as usize;
                    }
                    _ => {
                        record_worker_failure(report, &format!("CUDA worker exited with {status}"))
                    }
                },
                Err(error) => record_worker_failure(report, &format!("start CUDA worker: {error}")),
            }
        }
    }

    impl Check {
        fn name(self) -> &'static str {
            match self {
                Self::Logits => "logits",
                Self::Decode => "decode",
            }
        }
    }

    fn record_worker_failure(report: &mut Report, reason: &str) {
        for check in [Check::Logits, Check::Decode] {
            report.record(check.name(), Ok((false, reason.to_owned())), false);
        }
    }

    pub fn worker(args: &WorkerArgs) -> i32 {
        let mut report = Report::default();
        if let Err(error) = run_worker(args, &mut report) {
            record_worker_failure(&mut report, &format!("{error:#}"));
        }
        if report.failed == 0 {
            0
        } else {
            WORKER_FAILURE_BASE + report.failed as i32
        }
    }

    fn run_worker(args: &WorkerArgs, report: &mut Report) -> Result<()> {
        ensure!(
            unsafe { sys::is_culib_present() },
            "{}",
            gpus::NO_DRIVER_MESSAGE
        );
        let count = CudaContext::device_count().context("enumerate CUDA devices in worker")?;
        ensure!(
            count > 0 && count == args.gpu_count,
            "expected {} visible GPUs, got {count}",
            args.gpu_count
        );
        let model = Model::load(&args.model)?;
        let dense = model_dense_bytes(&args.model)?;
        let (reference, routes) = read_reference(&args.reference)?;
        let logits = check_logits(&model, dense, args.cache_off, &reference, &routes);
        report.record("logits", logits, args.force_fail == Some(Check::Logits));
        let decode = check_decode(&model, dense, args.cache_off);
        report.record("decode", decode, args.force_fail == Some(Check::Decode));
        Ok(())
    }

    fn test_state(model: &Model, dense: u64, cache_off: bool) -> Result<CudaState<'_>> {
        let format = KvFormat::F32;
        let attention = AttentionFormat::default();
        let plan = plan_memory(
            model,
            dense,
            Reserve::default(),
            Some(PROMPT.len() + STEPS),
            cache_off.then_some(0),
            format,
            attention,
        )?;
        let state = plan.build(model, false, format, attention, PrefillActivations::F32)?;
        let has_cache = state.expert_pool().iter().any(|device| device.slots > 0);
        ensure!(
            !(cache_off && has_cache),
            "expert cache allocated with the cache off"
        );
        Ok(state)
    }

    fn check_logits(
        model: &Model,
        dense: u64,
        cache_off: bool,
        reference: &[Vec<f32>],
        routes: &[i32],
    ) -> Result<(bool, String)> {
        let mut state = test_state(model, dense, cache_off)?;
        state.force_routes(routes)?;
        let rows = state.prefill(&PROMPT)?;
        let comparison = LogitComparison::compare(&rows, reference)?;
        Ok((comparison.passed(), comparison.details()))
    }

    fn decode(model: &Model, dense: u64, cache_off: bool) -> Result<Vec<(usize, Vec<f32>)>> {
        let mut state = test_state(model, dense, cache_off)?;
        let mut token = Sampler::argmax(&state.prefill_last(&PROMPT)?)?;
        let mut steps = Vec::with_capacity(STEPS);
        for step in 1..=STEPS {
            let row = state
                .decode(token)
                .with_context(|| format!("decode step {step}"))?;
            let next =
                Sampler::argmax(&row).with_context(|| format!("logits at decode step {step}"))?;
            steps.push((token, row));
            token = next;
        }
        Ok(steps)
    }

    fn check_decode(model: &Model, dense: u64, cache_off: bool) -> Result<(bool, String)> {
        let first = decode(model, dense, cache_off).context("first greedy run")?;
        let second = decode(model, dense, cache_off).context("second greedy run")?;
        let mut token_matches = 0;
        let mut logit_matches = 0;
        for ((first_token, first_row), (second_token, second_row)) in first.iter().zip(&second) {
            token_matches += usize::from(first_token == second_token);
            logit_matches += usize::from(
                first_row.len() == second_row.len()
                    && first_row
                        .iter()
                        .zip(second_row)
                        .all(|(left, right)| left.to_bits() == right.to_bits()),
            );
        }
        Ok((
            token_matches == STEPS && logit_matches == STEPS,
            format!(
                "greedy repeatability: tokens {token_matches}/{STEPS}, \
                 byte-identical logit rows {logit_matches}/{STEPS}"
            ),
        ))
    }

    struct ReferenceFile(PathBuf);

    impl ReferenceFile {
        fn from_cpu(model: &Model) -> Result<Self> {
            let mut state = model.state();
            state.record_routes();
            let rows = state.prefill(&PROMPT)?;
            let routes = state.take_routes();
            let width = rows.first().context("no CPU logit rows")?.len();
            ensure!(
                rows.len() == PROMPT.len()
                    && width > 0
                    && rows.iter().all(|row| row.len() == width),
                "invalid CPU logit shape"
            );

            let (reference, file) = Self::create()?;
            let mut out = BufWriter::new(file);
            out.write_all(&u32::try_from(width)?.to_le_bytes())?;
            for row in rows {
                let bytes: Vec<_> = row.into_iter().flat_map(f32::to_le_bytes).collect();
                out.write_all(&bytes)?;
            }
            for id in routes {
                out.write_all(&i32::try_from(id)?.to_le_bytes())?;
            }
            out.flush()?;
            Ok(reference)
        }

        fn create() -> Result<(Self, File)> {
            let time = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
            let path =
                env::temp_dir().join(format!("bucle-doctor-{}-{time}.bin", std::process::id()));
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            let file = options
                .open(&path)
                .context("create temporary CPU reference")?;
            Ok((Self(path), file))
        }
    }

    impl Drop for ReferenceFile {
        fn drop(&mut self) {
            if let Err(error) = fs::remove_file(&self.0)
                && error.kind() != io::ErrorKind::NotFound
            {
                eprintln!("Could not remove temporary CPU reference: {error}");
            }
        }
    }

    fn read_reference(path: &Path) -> Result<(Vec<Vec<f32>>, Vec<i32>)> {
        let bytes = fs::read(path).context("read temporary CPU reference")?;
        let (words, tail) = bytes.as_chunks::<4>();
        let Some((width, payload)) = words.split_first().filter(|_| tail.is_empty()) else {
            bail!("invalid CPU reference file");
        };
        let width = usize::try_from(u32::from_le_bytes(*width))?;
        ensure!(width > 0, "empty CPU logit rows");
        let count = width
            .checked_mul(PROMPT.len())
            .context("invalid CPU logit shape")?;
        let (logits, routes) = payload
            .split_at_checked(count)
            .context("truncated CPU logit rows")?;
        let logits = logits
            .chunks_exact(width)
            .map(|row| row.iter().copied().map(f32::from_le_bytes).collect())
            .collect();
        let routes = routes.iter().copied().map(i32::from_le_bytes).collect();
        Ok((logits, routes))
    }
}

#[cfg(feature = "cuda")]
pub use cuda::{DoctorArgs, WorkerArgs, doctor, worker};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_l2_uses_the_reference_norm_and_checks_every_row() {
        let reference = vec![vec![3.0, 4.0], vec![3.0, 4.0]];
        let actual = vec![reference[0].clone(), vec![0.0, 4.0]];
        let comparison = LogitComparison::compare(&actual, &reference).unwrap();
        assert_eq!(comparison.max_error, 0.6);
        assert_eq!(comparison.worst_row, 1);
        assert_eq!(comparison.top1_matches, 2);
        assert!(!comparison.passed());
        let close = vec![vec![3.0001, 4.0], reference[1].clone()];
        assert!(
            LogitComparison::compare(&close, &reference)
                .unwrap()
                .passed()
        );
    }

    #[test]
    fn rejects_argmax_mismatch_even_below_the_error_limit() {
        let result =
            LogitComparison::compare(&[vec![1.0, 1.00001]], &[vec![1.00001, 1.0]]).unwrap();
        assert!(result.max_error < RELATIVE_LIMIT);
        assert_eq!(result.top1_matches, 0);
        assert!(!result.passed());
    }

    #[test]
    fn handles_zero_and_invalid_rows() {
        assert_eq!(compare_row(&[0.0, 0.0], &[0.0, 0.0]).unwrap(), (0.0, true));
        assert_eq!(compare_row(&[1.0, 0.0], &[0.0, 0.0]).unwrap(), (1e12, true));
        assert!(compare_row(&[], &[]).is_err());
        assert!(compare_row(&[0.0], &[0.0, 0.0]).is_err());
        assert!(compare_row(&[f32::NAN], &[0.0]).is_err());
    }

    #[test]
    fn formats_check_and_summary_lines() {
        let comparison = LogitComparison::compare(&[vec![1.0]], &[vec![1.0]]).unwrap();
        let details = comparison.details();
        let expected = "max relative L2 0.00000000e0 at row 0 (limit 1e-4), top-1 1/1";
        assert_eq!(
            check_line("logits", true, &details, false),
            format!("pass logits: {expected}")
        );
        assert_eq!(
            check_line("logits", true, &details, true),
            format!("FAIL logits: {expected} (forced failure)")
        );
        assert_eq!(
            check_line("decode", false, "different tokens", false),
            "FAIL decode: different tokens"
        );
        let report = Report {
            passed: 2,
            failed: 1,
        };
        assert_eq!(report.summary(), "Doctor summary: 2 passed, 1 failed");
    }
}
