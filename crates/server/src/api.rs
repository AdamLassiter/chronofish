use std::collections::HashMap;
use std::fmt::Display;
use std::sync::{Arc, Mutex};

use argon2::Argon2;
use argon2::password_hash::{PasswordHash, PasswordHasher, PasswordVerifier, SaltString};
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use chronofish_core::{AiPlayer, Game, GameView, Move, PlayerAction, Ruleset, Side};
use rand_core::OsRng;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tower_http::trace::TraceLayer;
use uuid::Uuid;

use crate::analysis::AnalysisEngine;
use crate::db::{BugReport, Database, GameSummary, Job, MoveRecord, StoredGame, UserRecord};
use crate::jobs::JobSignal;
use crate::web;

/// A loaded bot. Its capabilities are read once at startup, so listing and challenging
/// bots never waits on one that is busy choosing a move.
pub(crate) struct BotEntry {
    pub supported_rulesets: Vec<Ruleset>,
    pub reference_rules: bool,
    /// False for a bot that can't play the reference rules other bots require.
    pub reference_capable: bool,
    /// Held only while this bot chooses an action. Bots keep search state between
    /// calls, so one bot thinks about one position at a time; different bots run in
    /// parallel.
    pub player: Mutex<Box<dyn AiPlayer>>,
}

/// Loaded bots by account id. Fixed after startup, so it needs no lock of its own.
type BotMap = HashMap<i64, BotEntry>;

#[derive(Clone)]
pub struct AppState {
    pub(crate) database: Database,
    pub(crate) bots: Arc<BotMap>,
    bug_admin_token: Option<String>,
    /// Latest evaluation per game. Held while searching, so one search runs at a time.
    evaluations: Arc<Mutex<HashMap<i64, Evaluation>>>,
    /// Engines offered for reviewing finished games.
    pub(crate) analysis_engines: Arc<Vec<AnalysisEngine>>,
    /// Wakes the job worker when a job is queued.
    pub(crate) jobs: JobSignal,
}

/// Engine verdict on a game's last submitted position. Staged moves are ignored.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct Evaluation {
    /// Move sequence that produced the evaluated position; zero is the start.
    sequence: i64,
    /// White's advantage on [-1, 1]: +1 is a won game for White, -1 for Black.
    white_score: f32,
    /// Material-style score in centipawns for White, absent for forced or final results.
    centipawns: Option<i32>,
    /// Side that has won, or that the search found a forced win for.
    winner: Option<Side>,
    /// Whether the game is over rather than merely forced.
    finished: bool,
    engine: &'static str,
    /// Cache key from [`position_key`], so an undone turn reuses its earlier search.
    #[serde(skip)]
    position: (u64, Side, bool),
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RegisterBody {
    username: String,
    display_name: Option<String>,
    password: String,
}

#[derive(Deserialize)]
struct LoginBody {
    username: String,
    password: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SessionResponse {
    token: String,
    user: Me,
}

/// The signed-in account. Only its owner learns whether it is an administrator.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Me {
    #[serde(flatten)]
    user: UserRecord,
    is_admin: bool,
}

fn me_for(state: &AppState, user: UserRecord) -> Result<Me, ApiError> {
    Ok(Me {
        is_admin: state
            .database
            .is_admin(user.id)
            .map_err(ApiError::internal)?,
        user,
    })
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CreateGameBody {
    opponent: String,
    ruleset: String,
    play_as: String,
}

#[derive(Deserialize)]
struct MoveBody {
    version: i64,
    movement: Move,
}

#[derive(Deserialize)]
struct VersionBody {
    version: i64,
}

#[derive(Deserialize)]
struct AnalysisBody {
    engine: String,
}

#[derive(Serialize)]
struct AnalysisEngineInfo {
    id: &'static str,
    name: &'static str,
}

/// One engine's review of a game: queued, running, done (with its result), or failed.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct AnalysisStatus {
    engine: String,
    engine_name: String,
    status: String,
    /// Positions scored so far, out of `total`.
    progress: i64,
    total: i64,
    error: Option<String>,
    result: Option<serde_json::Value>,
    requested_at: i64,
    finished_at: Option<i64>,
}

#[derive(Serialize)]
struct GameAnalyses {
    /// Engines that can review this game.
    engines: Vec<AnalysisEngineInfo>,
    analyses: Vec<AnalysisStatus>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BugReportBody {
    version: i64,
    expected_behavior: String,
    actual_behavior: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BugReportReceipt {
    id: i64,
    status: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GameDetail {
    summary: GameSummary,
    game: GameView,
    viewer_side: Option<Side>,
    history: Vec<MoveRecord>,
}

impl AppState {
    pub(crate) fn new(
        database: Database,
        players: Vec<Box<dyn AiPlayer>>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let mut bots = HashMap::new();
        for player in players {
            let profile = player.profile();
            let user = database.ensure_bot(
                profile.username,
                profile.display_name,
                crate::seed_rating(profile.username),
            )?;
            let supported_rulesets = [
                Ruleset::Standard,
                Ruleset::Multiverse,
                Ruleset::MultiverseVariant,
            ]
            .into_iter()
            .filter(|&ruleset| player.supports_ruleset(ruleset))
            .collect();
            bots.insert(
                user.id,
                BotEntry {
                    supported_rulesets,
                    reference_rules: player.requires_reference_rules(),
                    reference_capable: player.supports_reference_rules(),
                    player: Mutex::new(player),
                },
            );
        }
        Ok(Self {
            database,
            bots: Arc::new(bots),
            evaluations: Arc::new(Mutex::new(HashMap::new())),
            analysis_engines: Arc::new(Vec::new()),
            jobs: JobSignal::default(),
            bug_admin_token: std::env::var("CHRONOFISH_BUG_ADMIN_TOKEN")
                .ok()
                .map(|token| token.trim().to_owned())
                .filter(|token| !token.is_empty()),
        })
    }

    pub(crate) fn with_analysis_engines(mut self, engines: Vec<AnalysisEngine>) -> Self {
        self.analysis_engines = Arc::new(engines);
        self
    }

    /// Starts the background threads that run queued jobs (engine analyses and bot
    /// tournaments), and the scheduler that queues a bot tournament every night.
    ///
    /// `CHRONOFISH_TOURNAMENT_HOUR` sets the hour (UTC, default 4);
    /// `CHRONOFISH_TOURNAMENT=off` turns the nightly tournament off.
    pub fn spawn_background_work(&self) {
        let _ = crate::jobs::spawn_worker(self.clone(), crate::jobs::ANALYSIS);
        let _ = crate::jobs::spawn_worker(self.clone(), crate::jobs::TOURNAMENT);
        if std::env::var("CHRONOFISH_TOURNAMENT").is_ok_and(|value| value == "off") {
            tracing::info!("nightly bot tournament is off");
            return;
        }
        let hour = std::env::var("CHRONOFISH_TOURNAMENT_HOUR")
            .ok()
            .and_then(|value| value.parse().ok())
            .filter(|hour| *hour < 24)
            .unwrap_or(4);
        let _ = crate::jobs::spawn_tournament_scheduler(self.clone(), hour);
    }

    #[cfg(test)]
    fn with_bug_admin_token(mut self, token: &str) -> Self {
        self.bug_admin_token = Some(token.to_owned());
        self
    }
}

pub(crate) fn router(state: AppState) -> Router {
    Router::new()
        .route("/", get(web::index))
        .route("/app", get(web::index))
        .route("/assets/styles.css", get(web::styles))
        .route("/assets/favicon.svg", get(web::favicon))
        .route("/assets/rules.md", get(web::rules))
        .route("/assets/{file}", get(web::script))
        .route("/api/health", get(health))
        .route("/api/auth/register", post(register))
        .route("/api/auth/login", post(login))
        .route("/api/auth/logout", post(logout))
        .route("/api/me", get(me))
        .route("/api/users", get(users))
        .route("/api/leaderboard", get(leaderboard))
        .route("/api/games", get(games).post(create_game))
        .route("/api/games/{id}", get(get_game))
        .route("/api/games/{id}/evaluation", get(get_evaluation))
        .route(
            "/api/games/{id}/analyses",
            get(game_analyses).post(request_analysis),
        )
        .route("/api/games/{id}/moves", post(play_move))
        .route("/api/games/{id}/undo", post(undo_staged_move))
        .route("/api/games/{id}/submit", post(submit_turn))
        .route("/api/games/{id}/retry-ai", post(retry_ai))
        .route("/api/games/{id}/abandon", post(abandon_game))
        .route("/api/games/{id}/bugs", post(create_bug_report))
        .route("/api/admin/bugs", get(unresolved_bug_reports))
        .route("/api/admin/bugs/{id}/close", post(close_bug_report))
        .route("/api/admin/bugs/{id}/boards", get(bug_report_boards))
        .route("/api/admin/tournament", post(start_tournament))
        .route("/api/admin/jobs", get(admin_jobs))
        .fallback(web::not_found)
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn health() -> Json<serde_json::Value> {
    Json(json!({ "ok": true, "version": env!("CARGO_PKG_VERSION") }))
}

async fn register(
    State(state): State<AppState>,
    Json(body): Json<RegisterBody>,
) -> Result<Json<SessionResponse>, ApiError> {
    let username = validate_new_username(&body.username)?;
    validate_password(&body.password)?;
    let display_name = body
        .display_name
        .as_deref()
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or(&username);
    if display_name.chars().count() > 40 {
        return Err(ApiError::bad_request("display name is too long"));
    }
    let salt = SaltString::generate(&mut OsRng);
    let password_hash = Argon2::default()
        .hash_password(body.password.as_bytes(), &salt)
        .map_err(ApiError::internal)?
        .to_string();
    let user = state
        .database
        .create_human(&username, display_name, &password_hash)
        .map_err(|error| {
            if error.to_string().contains("UNIQUE constraint failed") {
                ApiError::conflict("that username is already registered")
            } else {
                ApiError::internal(error)
            }
        })?;
    create_session(&state, user)
}

async fn login(
    State(state): State<AppState>,
    Json(body): Json<LoginBody>,
) -> Result<Json<SessionResponse>, ApiError> {
    let username = normalize_username(&body.username);
    let record = state
        .database
        .auth_by_username(&username)
        .map_err(ApiError::internal)?
        .ok_or_else(|| ApiError::unauthorized("invalid username or password"))?;
    let encoded = record
        .password_hash
        .as_deref()
        .ok_or_else(|| ApiError::unauthorized("bot accounts cannot sign in"))?;
    let hash = PasswordHash::new(encoded).map_err(ApiError::internal)?;
    Argon2::default()
        .verify_password(body.password.as_bytes(), &hash)
        .map_err(|_| ApiError::unauthorized("invalid username or password"))?;
    create_session(&state, record.user)
}

fn create_session(state: &AppState, user: UserRecord) -> Result<Json<SessionResponse>, ApiError> {
    let token = Uuid::new_v4().to_string();
    state
        .database
        .create_session(user.id, &token)
        .map_err(ApiError::internal)?;
    Ok(Json(SessionResponse {
        token,
        user: me_for(state, user)?,
    }))
}

async fn logout(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, ApiError> {
    let token = bearer_token(&headers)?;
    state
        .database
        .delete_session(token)
        .map_err(ApiError::internal)?;
    Ok(Json(json!({ "ok": true })))
}

async fn me(State(state): State<AppState>, headers: HeaderMap) -> Result<Json<Me>, ApiError> {
    let user = authenticated_user(&state, &headers)?;
    Ok(Json(me_for(&state, user)?))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct LobbyUser {
    #[serde(flatten)]
    user: UserRecord,
    #[serde(skip_serializing_if = "Option::is_none")]
    supported_rulesets: Option<Vec<Ruleset>>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    reference_rules: bool,
}

async fn users(State(state): State<AppState>) -> Result<Json<Vec<LobbyUser>>, ApiError> {
    let users = state.database.leaderboard().map_err(ApiError::internal)?;
    let bots = &state.bots;
    Ok(Json(
        users
            .into_iter()
            .map(|user| {
                // A bot account that no longer has a player keeps its history and
                // rating but supports no ruleset, so it cannot be challenged.
                let supported_rulesets = user.is_bot.then(|| {
                    bots.get(&user.id)
                        .map_or_else(Vec::new, |bot| bot.supported_rulesets.clone())
                });
                LobbyUser {
                    reference_rules: bots.get(&user.id).is_some_and(|bot| bot.reference_rules),
                    user,
                    supported_rulesets,
                }
            })
            .collect(),
    ))
}

async fn leaderboard(State(state): State<AppState>) -> Result<Json<Vec<UserRecord>>, ApiError> {
    Ok(Json(
        state.database.leaderboard().map_err(ApiError::internal)?,
    ))
}

async fn games(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Vec<GameSummary>>, ApiError> {
    let user = authenticated_user(&state, &headers)?;
    Ok(Json(
        state
            .database
            .games_for_user(user.id)
            .map_err(ApiError::internal)?,
    ))
}

async fn run_game_work<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(ApiError::internal)?
}

async fn create_game(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<CreateGameBody>,
) -> Result<Json<GameDetail>, ApiError> {
    run_game_work(move || {
        let user = authenticated_user(&state, &headers)?;
        let opponent_name = normalize_username(&body.opponent);
        let opponent = state
            .database
            .auth_by_username(&opponent_name)
            .map_err(ApiError::internal)?
            .map(|record| record.user)
            .ok_or_else(|| ApiError::not_found("opponent not found"))?;
        if opponent.id == user.id {
            return Err(ApiError::bad_request("choose a different opponent"));
        }
        let ruleset = parse_ruleset(&body.ruleset)?;
        let reference = if opponent.is_bot {
            let bot = state
                .bots
                .get(&opponent.id)
                .ok_or_else(|| ApiError::bad_request("that bot is unavailable"))?;
            if !bot.supported_rulesets.contains(&ruleset) {
                return Err(ApiError::bad_request("that bot does not play this ruleset"));
            }
            bot.reference_rules
        } else {
            false
        };
        let initial = if reference {
            chronofish_core::Game::new_reference(ruleset)
        } else {
            chronofish_core::Game::new(ruleset)
        };
        let (attacker, defender) = match body.play_as.as_str() {
            "white" | "attacker" => (user.id, opponent.id),
            "black" | "defender" => (opponent.id, user.id),
            _ => return Err(ApiError::bad_request("playAs must be white or black")),
        };
        let game = state
            .database
            .create_game(&initial, attacker, defender)
            .map_err(ApiError::internal)?;
        let game = advance_bots(&state, game)?;
        Ok(Json(game_detail(&state, &game, user.id)?))
    })
    .await
}

async fn get_game(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Result<Json<GameDetail>, ApiError> {
    run_game_work(move || {
        let user = authenticated_user(&state, &headers)?;
        let game = load_participating_game(&state, id, user.id)?;
        Ok(Json(game_detail(&state, &game, user.id)?))
    })
    .await
}

async fn get_evaluation(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Result<Json<Evaluation>, ApiError> {
    run_game_work(move || {
        let user = authenticated_user(&state, &headers)?;
        let stored = load_participating_game(&state, id, user.id)?;
        Ok(Json(evaluate_submitted(&state, &stored)?))
    })
    .await
}

/// Search budget for the evaluation bar. Node budgets alone don't bound time: on a
/// large 5D position even the medium budget takes about ten seconds. So search with the
/// hard node budget, but stop at a fixed time and keep the deepest finished result.
const EVALUATION_NODES: usize = chronofish_classic::BlueshiftLevel::Hard.max_nodes();
const EVALUATION_TIME: std::time::Duration = std::time::Duration::from_millis(1500);

fn evaluate_submitted(state: &AppState, stored: &StoredGame) -> Result<Evaluation, ApiError> {
    let (sequence, game) = if stored.game.has_staged_moves() {
        state
            .database
            .latest_submitted_state(stored.id)
            .map_err(ApiError::internal)?
            .unwrap_or_else(|| (0, stored.initial_game()))
    } else {
        (stored.version, stored.game.clone())
    };
    let mut cache = state.evaluations.lock().expect("evaluation mutex poisoned");
    let position = position_key(stored, &game);
    if let Some(cached) = cache
        .get(&stored.id)
        .filter(|cached| cached.position == position)
    {
        return Ok(Evaluation {
            sequence,
            ..cached.clone()
        });
    }
    let evaluation = evaluate_position(stored, sequence, &game);
    cache.insert(stored.id, evaluation.clone());
    Ok(evaluation)
}

fn evaluate_position(
    stored: &StoredGame,
    sequence: i64,
    game: &chronofish_core::Game,
) -> Evaluation {
    use chronofish_classic::eval::MATE_THRESHOLD;

    let engine = "Deep Blueshift";
    let final_winner = if let Some(outcome) = game.outcome() {
        Some(outcome.winner)
    } else if stored.status != "active" {
        Some(stored.winner_id.map(|winner| {
            if winner == stored.attacker.id {
                Side::White
            } else {
                Side::Black
            }
        }))
    } else {
        None
    };
    if let Some(winner) = final_winner {
        return Evaluation {
            sequence,
            white_score: winner.map_or(0.0, white_sign),
            centipawns: None,
            winner,
            finished: true,
            engine,
            position: position_key(stored, game),
        };
    }
    let score = chronofish_classic::DeepBlueshift::level(chronofish_classic::BlueshiftLevel::Hard)
        .with_max_nodes(EVALUATION_NODES)
        .with_time_limit(EVALUATION_TIME)
        .evaluate(game)
        .unwrap_or(0);
    let white = if game.turn() == Side::White {
        score
    } else {
        -score
    };
    let forced = white.abs() >= MATE_THRESHOLD;
    Evaluation {
        sequence,
        white_score: chronofish_classic::eval::squash(white),
        centipawns: (!forced).then_some(white),
        winner: forced.then_some(if white > 0 { Side::White } else { Side::Black }),
        finished: false,
        engine,
        position: position_key(stored, game),
    }
}

/// Position hash, side to move, and whether the game is still being played.
fn position_key(stored: &StoredGame, game: &chronofish_core::Game) -> (u64, Side, bool) {
    (
        game.position_hash(),
        game.turn(),
        stored.status == "active" && game.outcome().is_none(),
    )
}

const fn white_sign(side: Side) -> f32 {
    match side {
        Side::White => 1.0,
        Side::Black => -1.0,
    }
}

async fn game_analyses(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Result<Json<GameAnalyses>, ApiError> {
    run_game_work(move || {
        let user = authenticated_user(&state, &headers)?;
        let stored = load_participating_game(&state, id, user.id)?;
        Ok(Json(analyses_for(&state, &stored)?))
    })
    .await
}

async fn request_analysis(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Json(body): Json<AnalysisBody>,
) -> Result<Json<GameAnalyses>, ApiError> {
    run_game_work(move || {
        let user = authenticated_user(&state, &headers)?;
        let stored = load_participating_game(&state, id, user.id)?;
        if stored.status == "active" {
            return Err(ApiError::bad_request(
                "finish the game before asking for an engine analysis",
            ));
        }
        let engine = state
            .analysis_engines
            .iter()
            .find(|engine| engine.id == body.engine && engine.supports(stored.ruleset))
            .ok_or_else(|| ApiError::bad_request("that engine can't analyse this game"))?;
        state
            .database
            .enqueue_job(
                "analysis",
                Some(stored.id),
                &format!("analysis:{}:{}", stored.id, engine.id),
                &json!({ "engine": engine.id }),
                Some(user.id),
            )
            .map_err(ApiError::internal)?;
        state.jobs.notify();
        Ok(Json(analyses_for(&state, &stored)?))
    })
    .await
}

fn analyses_for(state: &AppState, stored: &StoredGame) -> Result<GameAnalyses, ApiError> {
    let jobs = state
        .database
        .jobs_for_game(stored.id, "analysis")
        .map_err(ApiError::internal)?;
    let name = |id: &str| {
        state
            .analysis_engines
            .iter()
            .find(|engine| engine.id == id)
            .map_or_else(|| id.to_owned(), |engine| engine.name.to_owned())
    };
    Ok(GameAnalyses {
        engines: state
            .analysis_engines
            .iter()
            .filter(|engine| engine.supports(stored.ruleset))
            .map(|engine| AnalysisEngineInfo {
                id: engine.id,
                name: engine.name,
            })
            .collect(),
        analyses: jobs
            .into_iter()
            .map(|job: Job| {
                let engine = job.payload["engine"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned();
                AnalysisStatus {
                    engine_name: name(&engine),
                    engine,
                    status: job.status,
                    progress: job.progress,
                    total: job.total,
                    error: job.error,
                    result: job.result,
                    requested_at: job.created_at,
                    finished_at: job.finished_at,
                }
            })
            .collect(),
    })
}

async fn play_move(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Json(body): Json<MoveBody>,
) -> Result<Json<GameDetail>, ApiError> {
    run_game_work(move || {
        let user = authenticated_user(&state, &headers)?;
        let mut stored = load_participating_game(&state, id, user.id)?;
        ensure_actor(&stored, &user, body.version)?;
        stored
            .game
            .apply_move(body.movement)
            .map_err(|error| ApiError::bad_request(error.to_string()))?;
        let action = PlayerAction::Move {
            movement: body.movement,
        };
        stored.version = state
            .database
            .save_action(
                stored.id,
                stored.version,
                user.id,
                &serde_json::to_string(&action).map_err(ApiError::internal)?,
                &stored.game,
            )
            .map_err(|error| ApiError::conflict(error.to_string()))?;
        let stored = reload_and_advance_bots(&state, stored.id)?;
        Ok(Json(game_detail(&state, &stored, user.id)?))
    })
    .await
}

async fn submit_turn(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Json(body): Json<VersionBody>,
) -> Result<Json<GameDetail>, ApiError> {
    run_game_work(move || {
        let user = authenticated_user(&state, &headers)?;
        let mut stored = load_participating_game(&state, id, user.id)?;
        ensure_actor(&stored, &user, body.version)?;
        stored
            .game
            .submit_turn()
            .map_err(|error| ApiError::bad_request(error.to_string()))?;
        let action = PlayerAction::SubmitTurn;
        stored.version = state
            .database
            .save_action(
                stored.id,
                stored.version,
                user.id,
                &serde_json::to_string(&action).map_err(ApiError::internal)?,
                &stored.game,
            )
            .map_err(|error| ApiError::conflict(error.to_string()))?;
        let stored = reload_and_advance_bots(&state, stored.id)?;
        Ok(Json(game_detail(&state, &stored, user.id)?))
    })
    .await
}

async fn undo_staged_move(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Json(body): Json<VersionBody>,
) -> Result<Json<GameDetail>, ApiError> {
    run_game_work(move || {
        let user = authenticated_user(&state, &headers)?;
        let mut stored = load_participating_game(&state, id, user.id)?;
        ensure_actor(&stored, &user, body.version)?;
        if !stored.game.has_staged_moves() {
            return Err(ApiError::bad_request("there is no staged move to undo"));
        }
        stored
            .game
            .undo_staged_move()
            .map_err(|error| ApiError::bad_request(error.to_string()))?;
        stored.version = state
            .database
            .save_action(
                stored.id,
                stored.version,
                user.id,
                &json!({ "type": "undoStagedMove" }).to_string(),
                &stored.game,
            )
            .map_err(|error| ApiError::conflict(error.to_string()))?;
        Ok(Json(game_detail(&state, &stored, user.id)?))
    })
    .await
}

async fn retry_ai(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Json(body): Json<VersionBody>,
) -> Result<Json<GameDetail>, ApiError> {
    run_game_work(move || {
        let user = authenticated_user(&state, &headers)?;
        let mut stored = load_participating_game(&state, id, user.id)?;
        ensure_current_active(&stored, body.version)?;
        if !stored.side_user(stored.game.turn()).is_bot {
            return Err(ApiError::conflict("the current player is not an AI"));
        }
        repair_failed_bot_turn(&state, &mut stored)?;
        let stored = advance_bots(&state, stored)?;
        Ok(Json(game_detail(&state, &stored, user.id)?))
    })
    .await
}

async fn abandon_game(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Json(body): Json<VersionBody>,
) -> Result<Json<GameDetail>, ApiError> {
    run_game_work(move || {
        let user = authenticated_user(&state, &headers)?;
        let mut stored = load_participating_game(&state, id, user.id)?;
        ensure_current_active(&stored, body.version)?;
        let side = if stored.attacker.id == user.id {
            Side::White
        } else {
            Side::Black
        };
        stored
            .game
            .concede(side)
            .map_err(|error| ApiError::conflict(error.to_string()))?;
        stored.version = state
            .database
            .save_action(
                stored.id,
                stored.version,
                user.id,
                &json!({ "type": "concede" }).to_string(),
                &stored.game,
            )
            .map_err(|error| ApiError::conflict(error.to_string()))?;
        let stored = state
            .database
            .game_by_id(stored.id)
            .map_err(ApiError::internal)?
            .ok_or_else(|| ApiError::not_found("game disappeared"))?;
        Ok(Json(game_detail(&state, &stored, user.id)?))
    })
    .await
}

async fn create_bug_report(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Json(body): Json<BugReportBody>,
) -> Result<(StatusCode, Json<BugReportReceipt>), ApiError> {
    let user = authenticated_user(&state, &headers)?;
    let stored = load_participating_game(&state, id, user.id)?;
    if stored.version != body.version {
        return Err(ApiError::conflict(
            "game changed; wait for it to refresh, then submit the preserved report again",
        ));
    }
    let expected_behavior =
        validate_bug_description("expected behaviour", &body.expected_behavior)?;
    let actual_behavior = validate_bug_description("actual behaviour", &body.actual_behavior)?;
    let report = state
        .database
        .create_bug_report(
            id,
            user.id,
            body.version,
            &expected_behavior,
            &actual_behavior,
            env!("CARGO_PKG_VERSION"),
        )
        .map_err(ApiError::internal)?
        .ok_or_else(|| {
            ApiError::conflict(
                "game changed; wait for it to refresh, then submit the preserved report again",
            )
        })?;
    Ok((
        StatusCode::CREATED,
        Json(BugReportReceipt {
            id: report.id,
            status: report.status,
        }),
    ))
}

/// The most recent queued, running and finished jobs, newest first.
async fn admin_jobs(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Vec<crate::db::JobSummary>>, ApiError> {
    run_game_work(move || {
        require_admin(&state, &headers)?;
        Ok(Json(
            state
                .database
                .recent_jobs(200)
                .map_err(ApiError::internal)?,
        ))
    })
    .await
}

/// Queues a bot tournament now, outside the nightly schedule.
async fn start_tournament(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, ApiError> {
    let admin = require_admin(&state, &headers)?;
    run_game_work(move || {
        let day = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(ApiError::internal)?
            .as_secs()
            / 86_400;
        let queued = crate::tournament::enqueue(&state, day, admin).map_err(ApiError::internal)?;
        Ok(Json(json!({ "queued": queued })))
    })
    .await
}

async fn unresolved_bug_reports(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Vec<BugReport>>, ApiError> {
    require_admin(&state, &headers)?;
    Ok(Json(
        state
            .database
            .unresolved_bug_reports()
            .map_err(ApiError::internal)?,
    ))
}

/// The boards of the game as it stood when a bug was reported, in the same form the
/// game page draws, so an administrator can see what the reporter saw.
async fn bug_report_boards(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Result<Json<serde_json::Value>, ApiError> {
    require_admin(&state, &headers)?;
    let report = state
        .database
        .bug_report(id)
        .map_err(ApiError::internal)?
        .ok_or_else(|| ApiError::not_found("bug report not found"))?;
    let game: Game = serde_json::from_value(report.game_state).map_err(|error| {
        ApiError::conflict(format!(
            "this server version can't read the captured game state: {error}"
        ))
    })?;
    Ok(Json(json!({ "game": GameView::from_game(&game) })))
}

async fn close_bug_report(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Result<Json<BugReport>, ApiError> {
    require_admin(&state, &headers)?;
    let report = state
        .database
        .close_bug_report(id)
        .map_err(ApiError::internal)?
        .ok_or_else(|| ApiError::not_found("bug report not found"))?;
    Ok(Json(report))
}

fn validate_bug_description(label: &str, value: &str) -> Result<String, ApiError> {
    let value = value.trim();
    if value.is_empty() {
        return Err(ApiError::bad_request(format!("{label} is required")));
    }
    if value.chars().count() > 20_000 {
        return Err(ApiError::bad_request(format!(
            "{label} must be at most 20,000 characters"
        )));
    }
    Ok(value.to_owned())
}

/// Allows the configured administration token, or the session of an administrator.
/// Returns the administrator's account id, or `None` for the token.
fn require_admin(state: &AppState, headers: &HeaderMap) -> Result<Option<i64>, ApiError> {
    let supplied = bearer_token(headers)
        .map_err(|_| ApiError::unauthorized("administrator access is required"))?;
    if state.bug_admin_token.as_deref() == Some(supplied) {
        return Ok(None);
    }
    let user = state
        .database
        .user_for_session(supplied)
        .map_err(ApiError::internal)?
        .ok_or_else(|| ApiError::unauthorized("administrator access is required"))?;
    if state
        .database
        .is_admin(user.id)
        .map_err(ApiError::internal)?
    {
        Ok(Some(user.id))
    } else {
        Err(ApiError::forbidden("administrator access is required"))
    }
}

fn ensure_current_active(stored: &StoredGame, version: i64) -> Result<(), ApiError> {
    if stored.version != version {
        return Err(ApiError::conflict("game changed; reload before acting"));
    }
    if stored.status != "active" || stored.game.outcome().is_some() {
        return Err(ApiError::conflict("the game is already finished"));
    }
    Ok(())
}

fn ensure_actor(stored: &StoredGame, user: &UserRecord, version: i64) -> Result<(), ApiError> {
    ensure_current_active(stored, version)?;
    if stored.side_user(stored.game.turn()).id != user.id {
        return Err(ApiError::forbidden("it is not your turn"));
    }
    Ok(())
}

fn advance_bots(state: &AppState, mut stored: StoredGame) -> Result<StoredGame, ApiError> {
    for _ in 0..512 {
        if stored.game.outcome().is_some() {
            break;
        }
        let actor = stored.side_user(stored.game.turn()).clone();
        if !actor.is_bot {
            break;
        }
        let bot = state
            .bots
            .get(&actor.id)
            .ok_or_else(|| ApiError::internal("bot account has no loaded implementation"))?;
        let action = bot
            .player
            .lock()
            .map_err(|_| ApiError::internal("bot mutex poisoned"))?
            .choose_action(&stored.game)
            .map_err(ApiError::internal)?;
        stored
            .game
            .apply_action(action.action)
            .map_err(|error| ApiError::internal(format!("bot returned illegal action: {error}")))?;
        stored.version = state
            .database
            .save_action(
                stored.id,
                stored.version,
                actor.id,
                &serde_json::to_string(&action).map_err(ApiError::internal)?,
                &stored.game,
            )
            .map_err(ApiError::internal)?;
    }
    state
        .database
        .game_by_id(stored.id)
        .map_err(ApiError::internal)?
        .ok_or_else(|| ApiError::not_found("game disappeared"))
}

fn repair_failed_bot_turn(state: &AppState, stored: &mut StoredGame) -> Result<(), ApiError> {
    // Games saved by older builds may contain one or more staged AI moves that
    // left the turn in check with no legal continuation. Explicit retry walks
    // those moves back until the bot has an authoritative action to search.
    for _ in 0..512 {
        if !stored.game.has_staged_moves() || !stored.game.legal_actions().is_empty() {
            return Ok(());
        }
        let actor = stored.side_user(stored.game.turn()).clone();
        stored.game.undo_staged_move().map_err(ApiError::internal)?;
        stored.version = state
            .database
            .save_action(
                stored.id,
                stored.version,
                actor.id,
                &json!({ "type": "undoFailedAiAction" }).to_string(),
                &stored.game,
            )
            .map_err(ApiError::internal)?;
    }
    Err(ApiError::internal(
        "failed AI turn exceeded the staged-action recovery limit",
    ))
}

fn reload_and_advance_bots(state: &AppState, id: i64) -> Result<StoredGame, ApiError> {
    let stored = state
        .database
        .game_by_id(id)
        .map_err(ApiError::internal)?
        .ok_or_else(|| ApiError::not_found("game not found"))?;
    advance_bots(state, stored)
}

fn game_detail(
    state: &AppState,
    game: &StoredGame,
    viewer_id: i64,
) -> Result<GameDetail, ApiError> {
    let viewer_side = if game.attacker.id == viewer_id {
        Some(Side::White)
    } else if game.defender.id == viewer_id {
        Some(Side::Black)
    } else {
        None
    };
    let history = state
        .database
        .moves_for_game(game.id)
        .map_err(ApiError::internal)?;
    Ok(GameDetail {
        summary: game.summary(),
        game: GameView::from_game(&game.game),
        viewer_side,
        history,
    })
}

fn load_participating_game(
    state: &AppState,
    id: i64,
    user_id: i64,
) -> Result<StoredGame, ApiError> {
    let game = state
        .database
        .game_by_id(id)
        .map_err(ApiError::internal)?
        .ok_or_else(|| ApiError::not_found("game not found"))?;
    if game.attacker.id != user_id && game.defender.id != user_id {
        return Err(ApiError::forbidden("you are not a player in this game"));
    }
    Ok(game)
}

fn authenticated_user(state: &AppState, headers: &HeaderMap) -> Result<UserRecord, ApiError> {
    state
        .database
        .user_for_session(bearer_token(headers)?)
        .map_err(ApiError::internal)?
        .ok_or_else(|| ApiError::unauthorized("session is invalid"))
}

fn bearer_token(headers: &HeaderMap) -> Result<&str, ApiError> {
    headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .filter(|token| !token.is_empty())
        .ok_or_else(|| ApiError::unauthorized("sign in first"))
}

/// Canonical form for looking up an existing account. Lookups don't apply the
/// registration rules: bot accounts are seeded by the server and may be longer
/// (`bot-deep-blueshift-medium` is 25 characters).
fn normalize_username(value: &str) -> String {
    value.trim().to_ascii_lowercase()
}

/// Canonical form of a username for a new account, which must fit the sign-up rules.
fn validate_new_username(value: &str) -> Result<String, ApiError> {
    let username = normalize_username(value);
    if !(3..=24).contains(&username.len())
        || !username
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, '-' | '_'))
    {
        return Err(ApiError::bad_request(
            "username must be 3-24 letters, numbers, hyphens, or underscores",
        ));
    }
    Ok(username)
}

fn validate_password(password: &str) -> Result<(), ApiError> {
    if password.len() < 8 || password.len() > 128 {
        return Err(ApiError::bad_request("password must be 8-128 characters"));
    }
    Ok(())
}

fn parse_ruleset(value: &str) -> Result<Ruleset, ApiError> {
    match value {
        "standard" | "classic" => Ok(Ruleset::Standard),
        "multiverse" => Ok(Ruleset::Multiverse),
        "multiverse-variant" | "variant" => Ok(Ruleset::MultiverseVariant),
        _ => Err(ApiError::bad_request("unknown ruleset")),
    }
}

impl ApiError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, message)
    }

    fn unauthorized(message: impl Into<String>) -> Self {
        Self::new(StatusCode::UNAUTHORIZED, message)
    }

    fn forbidden(message: impl Into<String>) -> Self {
        Self::new(StatusCode::FORBIDDEN, message)
    }

    fn not_found(message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, message)
    }

    fn conflict(message: impl Into<String>) -> Self {
        Self::new(StatusCode::CONFLICT, message)
    }

    fn internal(error: impl Display) -> Self {
        tracing::error!(%error, "request failed");
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "internal server error")
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({ "error": self.message }))).into_response()
    }
}

#[cfg(test)]
mod tests {
    use axum::body::{Body, to_bytes};
    use axum::http::Request;
    use serde_json::{Value, json};
    use tower::ServiceExt;

    use super::*;
    use chronofish_classic::{BlueshiftLevel, BobbyFissureBot, DeepBlueshift};
    use chronofish_core::{AiDecision, AiProfile, Game, Ruleset};

    struct FailsOnceBot {
        failed: bool,
    }

    impl AiPlayer for FailsOnceBot {
        fn profile(&self) -> AiProfile {
            AiProfile {
                username: "bot-flaky",
                display_name: "Flaky Bot",
            }
        }

        fn choose_action(&mut self, game: &Game) -> Result<AiDecision, String> {
            if !self.failed {
                self.failed = true;
                return Err("temporary search failure".to_owned());
            }
            let action = game
                .legal_actions()
                .into_iter()
                .next()
                .ok_or_else(|| "no legal action".to_owned())?;
            Ok(AiDecision {
                action,
                principal_variation: Vec::new(),
                root_value: None,
            })
        }
    }

    /// A bot that, once armed, stops mid-move until the test releases it.
    struct GateBot(Arc<(Mutex<(bool, bool)>, std::sync::Condvar)>);

    impl GateBot {
        /// Waits until the bot is stuck choosing a move.
        fn wait_until_thinking(gate: &(Mutex<(bool, bool)>, std::sync::Condvar)) {
            let (state, condvar) = gate;
            let guard = state.lock().unwrap();
            let (_guard, timeout) = condvar
                .wait_timeout_while(
                    guard,
                    std::time::Duration::from_secs(10),
                    |(thinking, _)| !*thinking,
                )
                .unwrap();
            assert!(!timeout.timed_out(), "the gate bot never started thinking");
        }

        fn release(gate: &(Mutex<(bool, bool)>, std::sync::Condvar)) {
            gate.0.lock().unwrap().1 = true;
            gate.1.notify_all();
        }
    }

    impl AiPlayer for GateBot {
        fn profile(&self) -> AiProfile {
            AiProfile {
                username: "bot-gate",
                display_name: "Gate Bot",
            }
        }

        fn choose_action(&mut self, game: &Game) -> Result<AiDecision, String> {
            let (state, condvar) = &*self.0;
            let mut guard = state.lock().unwrap();
            guard.0 = true;
            condvar.notify_all();
            let _released = condvar
                .wait_while(guard, |(_, released)| !*released)
                .unwrap();
            let action = game.legal_actions()[0];
            Ok(AiDecision {
                action,
                principal_variation: Vec::new(),
                root_value: None,
            })
        }
    }

    async fn request(
        app: &Router,
        method: &str,
        uri: &str,
        token: Option<&str>,
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        let mut builder = Request::builder().method(method).uri(uri);
        if let Some(token) = token {
            builder = builder.header("authorization", format!("Bearer {token}"));
        }
        let request = if let Some(body) = body {
            builder
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("request")
        } else {
            builder.body(Body::empty()).expect("request")
        };
        let response = app.clone().oneshot(request).await.expect("response");
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, value)
    }

    #[tokio::test]
    async fn rules_document_is_served_for_the_help_dialog() {
        let state =
            AppState::new(Database::in_memory().expect("database"), Vec::new()).expect("state");
        let response = router(state)
            .oneshot(
                Request::builder()
                    .uri("/assets/rules.md")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()["content-type"],
            "text/markdown; charset=utf-8"
        );
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        assert!(body.starts_with(b"# Rules"));
    }

    fn assert_bug_report_capture(
        report: &Value,
        game_id: i64,
        version: i64,
        played: &Value,
    ) -> i64 {
        assert_eq!(report["gameId"], game_id);
        assert_eq!(report["gameVersion"], version);
        assert_eq!(
            report["expectedBehavior"],
            "The rook should remain visible."
        );
        assert_eq!(report["actualBehavior"], "The rook disappeared.");
        assert_eq!(report["reporter"]["username"], "bug-reporter");
        assert_eq!(report["status"], "unresolved");
        assert_eq!(report["serverVersion"], env!("CARGO_PKG_VERSION"));
        assert_eq!(report["gameSummary"]["version"], version);
        assert!(report["gameState"].is_object());
        assert_eq!(
            report["history"]
                .as_array()
                .expect("captured history")
                .len(),
            played["history"].as_array().expect("live history").len()
        );
        assert!(report["history"][0]["state"].is_object());
        report["id"].as_i64().expect("report id")
    }

    #[tokio::test]
    async fn serves_the_built_frontend_and_assets() {
        let state =
            AppState::new(Database::in_memory().expect("database"), Vec::new()).expect("state");
        let app = router(state);

        for (uri, content_type) in [
            ("/app", "text/html; charset=utf-8"),
            ("/assets/app.js", "text/javascript; charset=utf-8"),
            ("/assets/styles.css", "text/css; charset=utf-8"),
            ("/assets/favicon.svg", "image/svg+xml"),
        ] {
            let response = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(uri)
                        .body(Body::empty())
                        .expect("request"),
                )
                .await
                .expect("response");
            assert_eq!(response.status(), StatusCode::OK, "{uri}");
            assert_eq!(
                response
                    .headers()
                    .get("content-type")
                    .expect("content type"),
                content_type,
                "{uri}"
            );
            assert!(
                !to_bytes(response.into_body(), usize::MAX)
                    .await
                    .expect("body")
                    .is_empty()
            );
        }
    }

    #[tokio::test]
    async fn account_game_and_authoritative_bot_reply_work_end_to_end() {
        let state = AppState::new(
            Database::in_memory().expect("database"),
            vec![Box::new(BobbyFissureBot::default())],
        )
        .expect("state");
        let app = router(state);

        let (status, session) = request(
            &app,
            "POST",
            "/api/auth/register",
            None,
            Some(json!({
                "username": "alice",
                "displayName": "Alice",
                "password": "correct horse battery staple"
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let token = session["token"].as_str().expect("token");

        let (status, created) = request(
            &app,
            "POST",
            "/api/games",
            Some(token),
            Some(json!({
                "opponent": "bot-bobby-fissure",
                "ruleset": "classic",
                "playAs": "attacker"
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(created["summary"]["version"], 0);
        let game_id = created["summary"]["id"].as_i64().expect("game id");
        let movement = created["game"]["legalActions"][0]["movement"].clone();

        let (status, updated) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/moves"),
            Some(token),
            Some(json!({ "version": 0, "movement": movement })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(updated["summary"]["version"], 2);
        assert_eq!(updated["history"].as_array().expect("history").len(), 2);
        assert_eq!(updated["game"]["turn"], "white");

        let (status, stale_response) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/moves"),
            Some(token),
            Some(json!({ "version": 0, "movement": movement })),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert!(stale_response["error"].as_str().is_some());
    }

    #[tokio::test]
    async fn a_thinking_bot_does_not_block_other_bots_or_the_lobby() {
        let gate = Arc::new((Mutex::new((false, false)), std::sync::Condvar::new()));
        let state = AppState::new(
            Database::in_memory().expect("database"),
            vec![
                Box::new(GateBot(gate.clone())),
                Box::new(BobbyFissureBot::default()),
            ],
        )
        .expect("state");
        let app = router(state);
        let (_, session) = request(
            &app,
            "POST",
            "/api/auth/register",
            None,
            Some(json!({ "username": "waiter", "password": "waiting-password" })),
        )
        .await;
        let token = session["token"].as_str().expect("token").to_owned();

        // Playing Black, the gate bot moves first and stays stuck mid-move.
        let stuck = tokio::spawn({
            let app = app.clone();
            let token = token.clone();
            async move {
                request(
                    &app,
                    "POST",
                    "/api/games",
                    Some(&token),
                    Some(json!({"opponent": "bot-gate", "ruleset": "standard", "playAs": "black"})),
                )
                .await
            }
        });
        tokio::task::spawn_blocking({
            let gate = gate.clone();
            move || GateBot::wait_until_thinking(&gate)
        })
        .await
        .unwrap();

        let limit = std::time::Duration::from_secs(10);
        let (status, users) = tokio::time::timeout(
            limit,
            request(&app, "GET", "/api/users", Some(&token), None),
        )
        .await
        .expect("the lobby answers while a bot thinks");
        assert_eq!(status, StatusCode::OK);
        let gate_user = users
            .as_array()
            .unwrap()
            .iter()
            .find(|user| user["username"] == "bot-gate")
            .expect("gate bot listed");
        assert_eq!(
            gate_user["supportedRulesets"],
            json!(["standard", "multiverse", "multiverse-variant"])
        );
        let (status, other) = tokio::time::timeout(
            limit,
            request(
                &app,
                "POST",
                "/api/games",
                Some(&token),
                Some(json!({"opponent": "bot-bobby-fissure", "ruleset": "standard", "playAs": "black"})),
            ),
        )
        .await
        .expect("another bot moves while the first thinks");
        assert_eq!(status, StatusCode::OK, "{other}");
        assert_eq!(other["game"]["turn"], "black", "Bobby Fissure has replied");

        GateBot::release(&gate);
        let (status, released) = tokio::time::timeout(limit, stuck)
            .await
            .expect("the gate bot finishes once released")
            .unwrap();
        assert_eq!(status, StatusCode::OK, "{released}");
        assert_eq!(released["game"]["turn"], "black");
    }

    #[tokio::test]
    async fn administrators_see_the_job_queue_and_bug_reports() {
        let database = Database::in_memory().expect("database");
        let state = AppState::new(database.clone(), vec![]).expect("state");
        let app = router(state);
        let mut tokens = Vec::new();
        for username in ["admin-user", "plain-user"] {
            let (_, session) = request(
                &app,
                "POST",
                "/api/auth/register",
                None,
                Some(json!({ "username": username, "password": "admin-password" })),
            )
            .await;
            assert_eq!(session["user"]["isAdmin"], false);
            tokens.push(session["token"].as_str().expect("token").to_owned());
        }
        database.grant_admins(&["admin-user".to_owned()]).unwrap();
        let (admin, plain) = (tokens[0].as_str(), tokens[1].as_str());

        let (_, me) = request(&app, "GET", "/api/me", Some(admin), None).await;
        assert_eq!(me["isAdmin"], true);
        assert_eq!(me["username"], "admin-user");
        let (_, leaders) = request(&app, "GET", "/api/leaderboard", None, None).await;
        assert!(
            leaders[0].get("isAdmin").is_none(),
            "other players can't see who the administrators are"
        );

        for path in ["/api/admin/jobs", "/api/admin/bugs"] {
            let (status, _) = request(&app, "GET", path, None, None).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
            let (status, _) = request(&app, "GET", path, Some(plain), None).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{path}");
            let (status, body) = request(&app, "GET", path, Some(admin), None).await;
            assert_eq!(status, StatusCode::OK, "{path}");
            assert_eq!(body, json!([]), "{path}");
        }
        let (status, _) = request(&app, "POST", "/api/admin/tournament", Some(admin), None).await;
        assert_eq!(status, StatusCode::OK);
        let (_, jobs) = request(&app, "GET", "/api/admin/jobs", Some(admin), None).await;
        assert_eq!(jobs[0]["kind"], "tournament");
        assert_eq!(jobs[0]["status"], "queued");
        assert_eq!(jobs[0]["requestedBy"], "admin-user");
    }

    #[tokio::test]
    async fn bots_with_names_longer_than_the_sign_up_limit_can_be_challenged() {
        let state = AppState::new(
            Database::in_memory().expect("database"),
            vec![Box::new(DeepBlueshift::level(BlueshiftLevel::Medium))],
        )
        .expect("state");
        let app = router(state);
        let (status, session) = request(
            &app,
            "POST",
            "/api/auth/register",
            None,
            Some(json!({"username": "challenger", "password": "correct horse battery staple"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let token = session["token"].as_str().expect("token");
        let opponent = "bot-deep-blueshift-medium";
        assert!(opponent.len() > 24);

        let (status, response) = request(
            &app,
            "POST",
            "/api/games",
            Some(token),
            Some(json!({"opponent": opponent, "ruleset": "standard", "playAs": "white"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{response}");

        let (status, _) = request(
            &app,
            "POST",
            "/api/auth/register",
            None,
            Some(json!({"username": "a".repeat(25), "password": "correct horse battery staple"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn reference_bots_are_offered_only_for_5d_games() {
        let state = AppState::new(
            Database::in_memory().expect("database"),
            vec![
                Box::new(kairos::KairosBot::default()),
                Box::new(chronofish_ftxi::LokiBot::default()),
            ],
        )
        .expect("state");
        let app = router(state);
        let (status, session) = request(
            &app,
            "POST",
            "/api/auth/register",
            None,
            Some(json!({
                "username": "reference-player",
                "password": "correct horse battery staple"
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let token = session["token"].as_str().expect("token");

        let (status, users) = request(&app, "GET", "/api/users", Some(token), None).await;
        assert_eq!(status, StatusCode::OK);
        for opponent in ["bot-kairos", "bot-loki"] {
            let bot = users
                .as_array()
                .expect("users")
                .iter()
                .find(|user| user["username"] == opponent)
                .expect("bot account");
            assert_eq!(bot["referenceRules"], true);
            assert_eq!(
                bot["supportedRulesets"],
                json!(["multiverse", "multiverse-variant"])
            );

            for (ruleset, expected) in [
                ("standard", StatusCode::BAD_REQUEST),
                ("multiverse", StatusCode::OK),
            ] {
                let (status, response) = request(
                    &app,
                    "POST",
                    "/api/games",
                    Some(token),
                    Some(json!({"opponent": opponent, "ruleset": ruleset, "playAs": "black"})),
                )
                .await;
                assert_eq!(status, expected, "{opponent}: {response}");
                if status == StatusCode::OK {
                    assert_eq!(response["game"]["turn"], "black");
                    assert_eq!(response["summary"]["version"], 2);
                }
            }
        }
    }

    #[tokio::test]
    async fn retired_bots_keep_their_accounts_but_cannot_be_challenged() {
        let database = Database::in_memory().expect("database");
        database
            .ensure_bot("bot-chronofish-gpu", "Chronofish GPU", 1500)
            .expect("retired bot");
        let app = router(AppState::new(database, Vec::new()).expect("state"));
        let (_, session) = request(
            &app,
            "POST",
            "/api/auth/register",
            None,
            Some(json!({
                "username": "retired-player",
                "password": "correct horse battery staple"
            })),
        )
        .await;
        let token = session["token"].as_str().expect("token");

        let (_, users) = request(&app, "GET", "/api/users", Some(token), None).await;
        let users = users.as_array().expect("users");
        let retired = users
            .iter()
            .find(|user| user["username"] == "bot-chronofish-gpu")
            .expect("retired account is still listed");
        assert_eq!(retired["supportedRulesets"], json!([]));
        let human = users
            .iter()
            .find(|user| user["username"] == "retired-player")
            .expect("human account");
        assert!(human["supportedRulesets"].is_null());

        let (status, _) = request(
            &app,
            "POST",
            "/api/games",
            Some(token),
            Some(
                json!({"opponent": "bot-chronofish-gpu", "ruleset": "standard", "playAs": "white"}),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn failed_ai_turn_can_be_retried_by_a_player() {
        let state = AppState::new(
            Database::in_memory().expect("database"),
            vec![Box::new(FailsOnceBot { failed: false })],
        )
        .expect("state");
        let app = router(state);
        let (_, session) = request(
            &app,
            "POST",
            "/api/auth/register",
            None,
            Some(json!({ "username": "retry-user", "password": "retry-password" })),
        )
        .await;
        let token = session["token"].as_str().expect("token");
        let (_, created) = request(
            &app,
            "POST",
            "/api/games",
            Some(token),
            Some(json!({
                "opponent": "bot-flaky",
                "ruleset": "standard",
                "playAs": "white"
            })),
        )
        .await;
        let game_id = created["summary"]["id"].as_i64().expect("game id");
        let movement = created["game"]["legalActions"][0]["movement"].clone();

        let (status, _) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/moves"),
            Some(token),
            Some(json!({ "version": 0, "movement": movement })),
        )
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);

        let (_, waiting) = request(
            &app,
            "GET",
            &format!("/api/games/{game_id}"),
            Some(token),
            None,
        )
        .await;
        assert_eq!(waiting["summary"]["version"], 1);
        assert_eq!(waiting["game"]["turn"], "black");

        let (status, retried) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/retry-ai"),
            Some(token),
            Some(json!({ "version": 1 })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(retried["summary"]["version"], 2);
        assert_eq!(retried["game"]["turn"], "white");
        assert_eq!(retried["history"].as_array().expect("history").len(), 2);

        let (status, response) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/retry-ai"),
            Some(token),
            Some(json!({ "version": 2 })),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(response["error"], "the current player is not an AI");
    }

    #[tokio::test]
    async fn player_can_undo_a_staged_move_before_submitting() {
        let state = AppState::new(
            Database::in_memory().expect("database"),
            vec![Box::new(BobbyFissureBot::default())],
        )
        .expect("state");
        let app = router(state);
        let (_, session) = request(
            &app,
            "POST",
            "/api/auth/register",
            None,
            Some(json!({ "username": "undo-user", "password": "undo-password" })),
        )
        .await;
        let token = session["token"].as_str().expect("token");
        let (_, created) = request(
            &app,
            "POST",
            "/api/games",
            Some(token),
            Some(json!({
                "opponent": "bot-bobby-fissure",
                "ruleset": "multiverse",
                "playAs": "white"
            })),
        )
        .await;
        let game_id = created["summary"]["id"].as_i64().expect("game id");
        let movement = created["game"]["legalActions"][0]["movement"].clone();

        let (status, staged) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/moves"),
            Some(token),
            Some(json!({ "version": 0, "movement": movement })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(staged["summary"]["version"], 1);
        assert_eq!(staged["game"]["hasStagedMoves"], true);

        let (status, undone) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/undo"),
            Some(token),
            Some(json!({ "version": 1 })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(undone["summary"]["version"], 2);
        assert_eq!(undone["game"]["hasStagedMoves"], false);
        assert_eq!(undone["game"]["turn"], "white");
        assert_eq!(undone["history"][1]["action"]["type"], "undoStagedMove");

        let (status, response) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/undo"),
            Some(token),
            Some(json!({ "version": 2 })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(response["error"], "there is no staged move to undo");
    }

    #[tokio::test]
    async fn evaluation_ignores_staged_moves_and_reports_white_advantage() {
        let state = AppState::new(
            Database::in_memory().expect("database"),
            vec![Box::new(BobbyFissureBot::default())],
        )
        .expect("state");
        let app = router(state);
        let (_, session) = request(
            &app,
            "POST",
            "/api/auth/register",
            None,
            Some(json!({ "username": "eval-user", "password": "eval-password" })),
        )
        .await;
        let token = session["token"].as_str().expect("token");
        let (_, created) = request(
            &app,
            "POST",
            "/api/games",
            Some(token),
            Some(json!({
                "opponent": "bot-bobby-fissure",
                "ruleset": "multiverse",
                "playAs": "white"
            })),
        )
        .await;
        let game_id = created["summary"]["id"].as_i64().expect("game id");
        let path = format!("/api/games/{game_id}/evaluation");

        let (status, start) = request(&app, "GET", &path, Some(token), None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(start["sequence"], 0);
        assert_eq!(start["finished"], false);
        assert_eq!(start["engine"], "Deep Blueshift");
        let score = start["whiteScore"].as_f64().expect("white score");
        assert!((-1.0..=1.0).contains(&score));

        let movement = created["game"]["legalActions"][0]["movement"].clone();
        let (_, staged) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/moves"),
            Some(token),
            Some(json!({ "version": 0, "movement": movement })),
        )
        .await;
        assert_eq!(staged["game"]["hasStagedMoves"], true);
        let (status, during) = request(&app, "GET", &path, Some(token), None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(during, start, "a staged move must not move the bar");

        let (status, _) = request(&app, "GET", &path, None, None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)] // One end-to-end walk through the analysis flow.
    async fn finished_games_can_be_queued_for_engine_analysis() {
        let state = AppState::new(
            Database::in_memory().expect("database"),
            vec![Box::new(BobbyFissureBot::default())],
        )
        .expect("state")
        .with_analysis_engines(vec![crate::analysis::AnalysisEngine {
            id: "deep-blueshift",
            name: "Deep Blueshift",
            rulesets: &[Ruleset::Standard],
            build: Arc::new(|_| Box::new(DeepBlueshift::level(BlueshiftLevel::Tiny))),
        }]);
        let app = router(state.clone());
        let (_, session) = request(
            &app,
            "POST",
            "/api/auth/register",
            None,
            Some(json!({ "username": "reviewer", "password": "review-password" })),
        )
        .await;
        let token = session["token"].as_str().expect("token");
        let (_, created) = request(
            &app,
            "POST",
            "/api/games",
            Some(token),
            Some(
                json!({"opponent": "bot-bobby-fissure", "ruleset": "standard", "playAs": "white"}),
            ),
        )
        .await;
        let game_id = created["summary"]["id"].as_i64().expect("game id");
        let analyses = format!("/api/games/{game_id}/analyses");
        let movement = created["game"]["legalActions"][0]["movement"].clone();
        let (status, played) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/moves"),
            Some(token),
            Some(json!({ "version": 0, "movement": movement })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let (status, listed) = request(&app, "GET", &analyses, Some(token), None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            listed["engines"],
            json!([{"id": "deep-blueshift", "name": "Deep Blueshift"}])
        );
        let (status, refused) = request(
            &app,
            "POST",
            &analyses,
            Some(token),
            Some(json!({ "engine": "deep-blueshift" })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");

        let (status, _) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/abandon"),
            Some(token),
            Some(json!({ "version": played["summary"]["version"] })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, _) = request(
            &app,
            "POST",
            &analyses,
            Some(token),
            Some(json!({ "engine": "bot-bobby-fissure" })),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "only analysis engines are offered"
        );
        let (status, queued) = request(
            &app,
            "POST",
            &analyses,
            Some(token),
            Some(json!({ "engine": "deep-blueshift" })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(queued["analyses"][0]["status"], "queued");
        let (_, games) = request(&app, "GET", "/api/games", Some(token), None).await;
        assert_eq!(games[0]["analysisStatus"], "queued");

        assert!(crate::jobs::run_next(&state, crate::jobs::ANALYSIS));
        assert!(!crate::jobs::run_next(&state, crate::jobs::ANALYSIS));
        let (_, done) = request(&app, "GET", &analyses, Some(token), None).await;
        let review = &done["analyses"][0];
        assert_eq!(review["status"], "done", "{review}");
        assert_eq!(review["engineName"], "Deep Blueshift");
        assert_eq!(review["progress"], review["total"]);
        // The player's move and the bot's reply are rated; the concession isn't.
        let actions = review["result"]["actions"].as_array().expect("actions");
        assert_eq!(actions.len(), 2);
        assert_eq!(actions[0]["side"], "white");
        assert_eq!(actions[0]["action"]["movement"], movement);
        let (_, games) = request(&app, "GET", "/api/games", Some(token), None).await;
        assert_eq!(games[0]["analysisStatus"], "done");
    }

    #[tokio::test]
    async fn abandoning_a_game_records_a_rated_concession_loss() {
        let state = AppState::new(
            Database::in_memory().expect("database"),
            vec![Box::new(BobbyFissureBot::default())],
        )
        .expect("state");
        let app = router(state);
        let (_, session) = request(
            &app,
            "POST",
            "/api/auth/register",
            None,
            Some(json!({ "username": "resigner", "password": "resign-password" })),
        )
        .await;
        let token = session["token"].as_str().expect("token");
        let (_, created) = request(
            &app,
            "POST",
            "/api/games",
            Some(token),
            Some(json!({
                "opponent": "bot-bobby-fissure",
                "ruleset": "standard",
                "playAs": "white"
            })),
        )
        .await;
        let game_id = created["summary"]["id"].as_i64().expect("game id");
        let winner_id = created["summary"]["black"]["id"].clone();

        let (status, abandoned) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/abandon"),
            Some(token),
            Some(json!({ "version": 0 })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(abandoned["summary"]["status"], "finished");
        assert_eq!(abandoned["summary"]["winnerId"], winner_id);
        assert_eq!(abandoned["game"]["outcome"]["winner"], "black");
        assert_eq!(abandoned["game"]["outcome"]["reason"], "concession");
        assert_eq!(abandoned["history"][0]["action"]["type"], "concede");

        let (_, leaders) = request(&app, "GET", "/api/leaderboard", None, None).await;
        let users = leaders.as_array().expect("leaderboard");
        let resigner = users
            .iter()
            .find(|user| user["username"] == "resigner")
            .expect("resigner");
        let bot = users
            .iter()
            .find(|user| user["username"] == "bot-bobby-fissure")
            .expect("bot");
        // The bot is seeded at 995, so beating a 1500 newcomer is an upset worth more than 16.
        let resigner_rating = resigner["rating"].as_i64().expect("rating");
        let bot_rating = bot["rating"].as_i64().expect("rating");
        assert!(resigner_rating < 1484, "{resigner_rating}");
        assert_eq!(bot_rating - 995, 1500 - resigner_rating);
        assert_eq!(resigner["gamesPlayed"], 1);
        assert_eq!(bot["gamesPlayed"], 1);

        let (status, _) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/abandon"),
            Some(token),
            Some(json!({ "version": 1 })),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn bug_reports_capture_the_game_and_require_admin_token_to_manage() {
        let state = AppState::new(
            Database::in_memory().expect("database"),
            vec![Box::new(BobbyFissureBot::default())],
        )
        .expect("state")
        .with_bug_admin_token("test-bug-admin-secret");
        let app = router(state);
        let (_, session) = request(
            &app,
            "POST",
            "/api/auth/register",
            None,
            Some(json!({
                "username": "bug-reporter",
                "displayName": "Bug Reporter",
                "password": "reporter-password"
            })),
        )
        .await;
        let token = session["token"].as_str().expect("token");
        let (_, created) = request(
            &app,
            "POST",
            "/api/games",
            Some(token),
            Some(json!({
                "opponent": "bot-bobby-fissure",
                "ruleset": "standard",
                "playAs": "white"
            })),
        )
        .await;
        let game_id = created["summary"]["id"].as_i64().expect("game id");
        let movement = created["game"]["legalActions"][0]["movement"].clone();
        let (_, played) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/moves"),
            Some(token),
            Some(json!({ "version": 0, "movement": movement })),
        )
        .await;
        let version = played["summary"]["version"].as_i64().expect("version");

        let (status, report) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/bugs"),
            Some(token),
            Some(json!({
                "version": version,
                "expectedBehavior": "  The rook should remain visible.  ",
                "actualBehavior": "The rook disappeared."
            })),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        let report_id = report["id"].as_i64().expect("report id");
        assert_eq!(report["status"], "unresolved");

        let (status, _) = request(&app, "GET", "/api/admin/bugs", None, None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _) = request(&app, "GET", "/api/admin/bugs", Some("wrong-secret"), None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);

        let (status, unresolved) = request(
            &app,
            "GET",
            "/api/admin/bugs",
            Some("test-bug-admin-secret"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(unresolved.as_array().expect("reports").len(), 1);
        assert_eq!(
            assert_bug_report_capture(&unresolved[0], game_id, version, &played),
            report_id
        );

        let boards_path = format!("/api/admin/bugs/{report_id}/boards");
        let (status, _) = request(&app, "GET", &boards_path, None, None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, boards) = request(
            &app,
            "GET",
            &boards_path,
            Some("test-bug-admin-secret"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{boards}");
        assert_eq!(
            boards["game"], played["game"],
            "the boards are the game as the reporter saw it"
        );
        let (status, _) = request(
            &app,
            "GET",
            "/api/admin/bugs/9999/boards",
            Some("test-bug-admin-secret"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let (status, closed) = request(
            &app,
            "POST",
            &format!("/api/admin/bugs/{report_id}/close"),
            Some("test-bug-admin-secret"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(closed["status"], "closed");
        assert!(closed["closedAt"].is_number());

        let (_, unresolved) = request(
            &app,
            "GET",
            "/api/admin/bugs",
            Some("test-bug-admin-secret"),
            None,
        )
        .await;
        let reports = unresolved.as_array().expect("reports");
        assert_eq!(reports.as_slice(), [] as [serde_json::Value; 0]);
    }

    #[tokio::test]
    async fn two_human_accounts_share_one_authoritative_game() {
        let state =
            AppState::new(Database::in_memory().expect("database"), Vec::new()).expect("state");
        let app = router(state);

        let (_, alice) = request(
            &app,
            "POST",
            "/api/auth/register",
            None,
            Some(json!({ "username": "alice2", "password": "alice-password" })),
        )
        .await;
        let (_, bob) = request(
            &app,
            "POST",
            "/api/auth/register",
            None,
            Some(json!({ "username": "bob2", "password": "bob-password" })),
        )
        .await;
        let alice_token = alice["token"].as_str().expect("alice token");
        let bob_token = bob["token"].as_str().expect("bob token");
        let (_, created) = request(
            &app,
            "POST",
            "/api/games",
            Some(alice_token),
            Some(json!({
                "opponent": "bob2",
                "ruleset": "classic",
                "playAs": "attacker"
            })),
        )
        .await;
        let game_id = created["summary"]["id"].as_i64().expect("game id");
        let attacker_move = created["game"]["legalActions"][0]["movement"].clone();

        let (status, bob_view) = request(
            &app,
            "GET",
            &format!("/api/games/{game_id}"),
            Some(bob_token),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(bob_view["viewerSide"], "black");

        let (status, _) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/moves"),
            Some(bob_token),
            Some(json!({ "version": 0, "movement": attacker_move })),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);

        let (status, after_alice) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/moves"),
            Some(alice_token),
            Some(json!({ "version": 0, "movement": attacker_move })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(after_alice["game"]["turn"], "black");
        let defender_move = after_alice["game"]["legalActions"][0]["movement"].clone();

        let (status, after_bob) = request(
            &app,
            "POST",
            &format!("/api/games/{game_id}/moves"),
            Some(bob_token),
            Some(json!({ "version": 1, "movement": defender_move })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(after_bob["summary"]["version"], 2);
        assert_eq!(after_bob["game"]["turn"], "white");
        assert_eq!(after_bob["history"].as_array().expect("history").len(), 2);
    }
}
