mod analysis;
mod api;
mod db;
mod jobs;
mod tournament;
mod web;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use chronofish_alphazero::{AlphaNowBot, ChronofishBot, PolicyValueNetwork, SearchConfig};
use chronofish_classic::{
    BlueshiftLevel, BobbyFissureBot, CarlsenConfig, DeepBlueshift, Grabablanca, MonteCarlsen,
};
use chronofish_core::Ruleset;
use db::Database;

pub use api::AppState;

impl AppState {
    /// Opens the `SQLite` database, applies migrations, and registers built-in bots.
    ///
    /// # Errors
    ///
    /// Returns an error if the database cannot be opened or initialized.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let database = Database::open(path)?;
        // CHRONOFISH_ADMINS: comma-separated usernames to make administrators.
        let admins: Vec<String> = std::env::var("CHRONOFISH_ADMINS")
            .unwrap_or_default()
            .split(',')
            .map(|name| name.trim().to_ascii_lowercase())
            .filter(|name| !name.is_empty())
            .collect();
        if !admins.is_empty() {
            let granted = database.grant_admins(&admins)?;
            tracing::info!(
                granted,
                listed = admins.len(),
                "administrator accounts granted"
            );
        }
        let search = SearchConfig {
            simulations: env_parse("CHRONOFISH_AZ_SIMULATIONS")?.unwrap_or(48),
            ..SearchConfig::default()
        };
        let network = load_network(
            std::env::var_os("CHRONOFISH_AZ_MODEL"),
            "models/training/best-v2.json",
            "Chronofish and AlphaNow",
        )?;
        let analysis_network = network.clone();
        let chronofish = network.clone().map_or_else(
            || ChronofishBot::bootstrap(search, 0x4d55_4e49_4e4e),
            |network| ChronofishBot::new(network, search, 0x4d55_4e49_4e4e),
        );
        let alpha_now = network.map_or_else(
            || AlphaNowBot::bootstrap(0x4e4f_5741_4c50_4841),
            AlphaNowBot::new,
        );
        let reference_network = load_network(
            std::env::var_os("CHRONOFISH_REFERENCE_AZ_MODEL"),
            "models/training/best-reference-v3.json",
            "Chronofish and AlphaNow (5D)",
        )?;
        let analysis_reference_network = reference_network.clone();
        let reference_chronofish = reference_network.clone().map_or_else(
            || ChronofishBot::bootstrap(search, 0x4d55_4e49_4e4e),
            |network| ChronofishBot::new(network, search, 0x4d55_4e49_4e4e),
        );
        let reference_now = reference_network.map_or_else(
            || AlphaNowBot::bootstrap(0x4e4f_5741_4c50_4841),
            AlphaNowBot::new,
        );
        let blueshift = DeepBlueshift::level(BlueshiftLevel::Hard).with_max_nodes(
            env_parse("CHRONOFISH_BLUESHIFT_NODES")?.unwrap_or(BlueshiftLevel::Hard.max_nodes()),
        );
        let carlsen = MonteCarlsen::new(
            CarlsenConfig {
                iterations: env_parse("CHRONOFISH_CARLSEN_ITERATIONS")?
                    .unwrap_or(CarlsenConfig::default().iterations),
                ..CarlsenConfig::default()
            },
            0x4d41_474e_5553_4d43,
        );
        let analysis_engines = analysis_engines(
            Duration::from_millis(env_parse("CHRONOFISH_ANALYSIS_MS")?.unwrap_or(2000)),
            SearchConfig {
                simulations: env_parse("CHRONOFISH_ANALYSIS_SIMULATIONS")?.unwrap_or(160),
                ..SearchConfig::default()
            },
            analysis_network,
            analysis_reference_network,
        );
        Ok(Self::new(
            database,
            vec![
                Box::new(BobbyFissureBot::default()),
                Box::new(kairos::KairosBot::default()),
                Box::new(chronofish_ftxi::LokiBot::default()),
                Box::new(Grabablanca::default()),
                Box::new(DeepBlueshift::level(BlueshiftLevel::Easy)),
                Box::new(DeepBlueshift::level(BlueshiftLevel::Medium)),
                Box::new(blueshift),
                Box::new(DeepBlueshift::level(BlueshiftLevel::Max)),
                Box::new(carlsen),
                Box::new(RulesetBot {
                    legacy: alpha_now,
                    reference: reference_now,
                }),
                Box::new(RulesetBot {
                    legacy: chronofish,
                    reference: reference_chronofish,
                }),
            ],
        )?
        .with_analysis_engines(analysis_engines))
    }
}

/// Engines offered for game reviews: those that search and report a position score.
/// Bobby Fissure (random), Grabablanca (one ply), `AlphaNow` (no search), Kairos and Loki
/// (no score) and Monte Carlsen (noisy rollouts) can't judge moves, so aren't offered.
fn analysis_engines(
    blueshift_time: Duration,
    search: SearchConfig,
    network: Option<PolicyValueNetwork>,
    reference_network: Option<PolicyValueNetwork>,
) -> Vec<analysis::AnalysisEngine> {
    const ALL: &[Ruleset] = &[
        Ruleset::Standard,
        Ruleset::Multiverse,
        Ruleset::MultiverseVariant,
    ];
    vec![
        analysis::AnalysisEngine {
            id: "deep-blueshift",
            name: "Deep Blueshift",
            rulesets: ALL,
            build: Arc::new(move |_| {
                Box::new(DeepBlueshift::level(BlueshiftLevel::Hard).with_time_limit(blueshift_time))
            }),
        },
        analysis::AnalysisEngine {
            id: "chronofish",
            name: "Chronofish",
            rulesets: ALL,
            build: Arc::new(move |game| {
                let network = if game.uses_reference_rules() {
                    &reference_network
                } else {
                    &network
                };
                Box::new(network.clone().map_or_else(
                    || ChronofishBot::bootstrap(search, 0x4d55_4e49_4e4e),
                    |network| ChronofishBot::new(network, search, 0x4d55_4e49_4e4e),
                ))
            }),
        },
    ]
}

struct RulesetBot<B> {
    legacy: B,
    reference: B,
}

impl<B: chronofish_core::AiPlayer> chronofish_core::AiPlayer for RulesetBot<B> {
    fn profile(&self) -> chronofish_core::AiProfile {
        self.legacy.profile()
    }

    fn choose_action(
        &mut self,
        game: &chronofish_core::Game,
    ) -> Result<chronofish_core::AiDecision, String> {
        if game.uses_reference_rules() {
            self.reference.choose_action(game)
        } else {
            self.legacy.choose_action(game)
        }
    }
}

/// Starting Elo for each bot account: the lower bound of its 95% interval from the
/// standard-chess calibration against Stockfish 1320/1600/2000
/// (`chronofish-benchmarks --tournament --calibrate`, 2026-11-25, one opening per pair).
/// Lower bounds keep new accounts from being overrated while the intervals are wide.
/// Uncalibrated bots start at the default 1500.
pub(crate) fn seed_rating(username: &str) -> i32 {
    match username {
        "bot-bobby-fissure" => 995,
        "bot-alpha-now" => 1034,
        "bot-grabablanca" => 1152,
        "bot-monte-carlsen" => 1159,
        "bot-deep-blueshift-easy" => 1263,
        "bot-deep-blueshift-medium" => 1416,
        "bot-deep-blueshift" => 1517,
        _ => 1500,
    }
}

fn env_parse<T: std::str::FromStr>(name: &str) -> Result<Option<T>, Box<dyn std::error::Error>>
where
    T::Err: std::error::Error + 'static,
{
    Ok(std::env::var(name)
        .ok()
        .map(|value| value.parse())
        .transpose()?)
}

/// Loads a checkpoint from an explicit path or the default location, or `None` to bootstrap.
fn load_network(
    explicit: Option<std::ffi::OsString>,
    default_path: &str,
    bots: &str,
) -> Result<Option<PolicyValueNetwork>, Box<dyn std::error::Error>> {
    if let Some(path) = explicit {
        return Ok(Some(PolicyValueNetwork::load(path)?));
    }
    if Path::new(default_path).exists() {
        return Ok(Some(PolicyValueNetwork::load(default_path)?));
    }
    tracing::warn!("{default_path} is absent; {bots} use an untrained bootstrap network");
    Ok(None)
}

pub fn build_app(state: AppState) -> Router {
    api::router(state)
}
