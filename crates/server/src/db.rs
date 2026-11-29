use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use chronofish_core::{Game, Ruleset, Side};
use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde::Serialize;

#[derive(Clone)]
pub(crate) struct Database {
    connection: Arc<Mutex<Connection>>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct UserRecord {
    pub id: i64,
    pub username: String,
    pub display_name: String,
    pub is_bot: bool,
    pub rating: i32,
    pub games_played: i32,
}

#[derive(Clone, Debug)]
pub(crate) struct AuthRecord {
    pub user: UserRecord,
    pub password_hash: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct StoredGame {
    pub id: i64,
    pub ruleset: Ruleset,
    pub status: String,
    pub attacker: UserRecord,
    pub defender: UserRecord,
    pub winner_id: Option<i64>,
    pub outcome_reason: Option<String>,
    pub game: Game,
    pub version: i64,
    pub created_at: i64,
    pub updated_at: i64,
    pub finished_at: Option<i64>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct GameSummary {
    pub id: i64,
    pub ruleset: String,
    pub status: String,
    pub white: UserRecord,
    pub black: UserRecord,
    pub winner_id: Option<i64>,
    pub outcome_reason: Option<String>,
    pub version: i64,
    pub created_at: i64,
    pub updated_at: i64,
    pub finished_at: Option<i64>,
    /// Best engine-analysis state for the game: `done` if any analysis finished, else
    /// the newest job's status. Filled in only for lobby listings.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub analysis_status: Option<String>,
}

/// One row of the `jobs` queue table.
#[derive(Clone, Debug)]
pub(crate) struct Job {
    pub id: i64,
    pub kind: String,
    pub game_id: Option<i64>,
    pub payload: serde_json::Value,
    pub status: String,
    pub progress: i64,
    pub total: i64,
    pub result: Option<serde_json::Value>,
    pub error: Option<String>,
    pub created_at: i64,
    pub finished_at: Option<i64>,
}

/// A job as listed for administrators: everything but its (possibly large) result.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JobSummary {
    pub id: i64,
    pub kind: String,
    pub game_id: Option<i64>,
    pub payload: serde_json::Value,
    pub status: String,
    pub progress: i64,
    pub total: i64,
    pub error: Option<String>,
    /// Display name of the account that asked for it; none for scheduled jobs.
    pub requested_by: Option<String>,
    pub created_at: i64,
    pub started_at: Option<i64>,
    pub finished_at: Option<i64>,
}

/// A recorded action together with the game state it produced.
#[derive(Clone, Debug)]
pub(crate) struct ActionState {
    pub sequence: i64,
    pub action: serde_json::Value,
    pub state: Game,
}

const JOB_COLUMNS: &str = "id, kind, game_id, payload_json, status, progress, total, result_json,
     error, created_at, finished_at";

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct MoveRecord {
    pub sequence: i64,
    pub actor: UserRecord,
    pub action: serde_json::Value,
    pub created_at: i64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DiagnosticMoveRecord {
    sequence: i64,
    actor: UserRecord,
    action: serde_json::Value,
    state: serde_json::Value,
    created_at: i64,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct BugReport {
    pub id: i64,
    pub game_id: i64,
    pub reporter: UserRecord,
    pub game_version: i64,
    pub expected_behavior: String,
    pub actual_behavior: String,
    pub game_summary: serde_json::Value,
    pub game_state: serde_json::Value,
    pub history: serde_json::Value,
    pub server_version: String,
    pub status: String,
    pub created_at: i64,
    pub closed_at: Option<i64>,
}

impl Database {
    pub fn open(path: impl AsRef<Path>) -> rusqlite::Result<Self> {
        let connection = Connection::open(path)?;
        connection.pragma_update(None, "foreign_keys", "ON")?;
        connection.pragma_update(None, "journal_mode", "WAL")?;
        let database = Self {
            connection: Arc::new(Mutex::new(connection)),
        };
        database.migrate()?;
        Ok(database)
    }

    #[cfg(test)]
    pub fn in_memory() -> rusqlite::Result<Self> {
        Self::open(":memory:")
    }

    fn migrate(&self) -> rusqlite::Result<()> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        connection.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                display_name TEXT NOT NULL,
                password_hash TEXT,
                is_bot INTEGER NOT NULL DEFAULT 0,
                is_admin INTEGER NOT NULL DEFAULT 0,
                rating INTEGER NOT NULL DEFAULT 1500,
                games_played INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS games (
                id INTEGER PRIMARY KEY,
                ruleset TEXT NOT NULL,
                status TEXT NOT NULL,
                attacker_id INTEGER NOT NULL REFERENCES users(id),
                defender_id INTEGER NOT NULL REFERENCES users(id),
                winner_id INTEGER REFERENCES users(id),
                outcome_reason TEXT,
                state_json TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 0,
                rated INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                finished_at INTEGER
            );
            CREATE TABLE IF NOT EXISTS moves (
                id INTEGER PRIMARY KEY,
                game_id INTEGER NOT NULL REFERENCES games(id) ON DELETE CASCADE,
                sequence INTEGER NOT NULL,
                actor_id INTEGER NOT NULL REFERENCES users(id),
                action_json TEXT NOT NULL,
                state_json TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                UNIQUE(game_id, sequence)
            );
            CREATE TABLE IF NOT EXISTS bug_reports (
                id INTEGER PRIMARY KEY,
                game_id INTEGER NOT NULL REFERENCES games(id),
                reporter_id INTEGER NOT NULL REFERENCES users(id),
                game_version INTEGER NOT NULL,
                expected_behavior TEXT NOT NULL,
                actual_behavior TEXT NOT NULL,
                game_summary_json TEXT NOT NULL,
                game_state_json TEXT NOT NULL,
                history_json TEXT NOT NULL,
                server_version TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'unresolved',
                created_at INTEGER NOT NULL,
                closed_at INTEGER
            );
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY,
                kind TEXT NOT NULL,
                game_id INTEGER REFERENCES games(id) ON DELETE CASCADE,
                dedupe_key TEXT UNIQUE,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                progress INTEGER NOT NULL DEFAULT 0,
                total INTEGER NOT NULL DEFAULT 0,
                result_json TEXT,
                error TEXT,
                requested_by INTEGER REFERENCES users(id),
                created_at INTEGER NOT NULL,
                started_at INTEGER,
                finished_at INTEGER
            );
            CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(status, id);
            CREATE INDEX IF NOT EXISTS jobs_game ON jobs(game_id, kind);
            -- A job left running by a process that stopped goes back on the queue.
            UPDATE jobs SET status = 'queued', started_at = NULL WHERE status = 'running';
            CREATE INDEX IF NOT EXISTS games_players ON games(attacker_id, defender_id, updated_at);
            CREATE INDEX IF NOT EXISTS moves_game ON moves(game_id, sequence);
            CREATE INDEX IF NOT EXISTS bug_reports_status ON bug_reports(status, created_at);
            -- The random baseline was renamed from Raven; keep its rating and games.
            UPDATE users SET username = 'bot-bobby-fissure', display_name = 'Bobby Fissure'
             WHERE username = 'bot-raven' AND is_bot = 1
               AND NOT EXISTS (SELECT 1 FROM users WHERE username = 'bot-bobby-fissure');
            -- Chronofish CPU and GPU merged into one bot; the CPU account carries on.
            UPDATE users SET username = 'bot-chronofish', display_name = 'Chronofish'
             WHERE username = 'bot-chronofish-cpu' AND is_bot = 1
               AND NOT EXISTS (SELECT 1 FROM users WHERE username = 'bot-chronofish');
            ",
        )?;
        add_column_once(
            &connection,
            "users",
            "is_admin",
            "INTEGER NOT NULL DEFAULT 0",
        )?;
        Ok(())
    }

    /// Whether the account may use the administration views.
    pub fn is_admin(&self, user_id: i64) -> rusqlite::Result<bool> {
        self.connection
            .lock()
            .expect("database mutex poisoned")
            .query_row(
                "SELECT is_admin FROM users WHERE id = ?1",
                [user_id],
                |row| row.get(0),
            )
            .optional()
            .map(|admin| admin.unwrap_or(false))
    }

    /// Makes the named human accounts administrators. Accounts that don't exist yet
    /// are skipped; grants are never revoked here. Returns how many were granted.
    pub fn grant_admins(&self, usernames: &[String]) -> rusqlite::Result<usize> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        let mut granted = 0;
        for username in usernames {
            granted += connection.execute(
                "UPDATE users SET is_admin = 1 WHERE username = ?1 AND is_bot = 0",
                [username],
            )?;
        }
        Ok(granted)
    }

    /// The most recent jobs of every kind, newest first, for the administration view.
    pub fn recent_jobs(&self, limit: i64) -> rusqlite::Result<Vec<JobSummary>> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        let mut statement = connection.prepare(
            "SELECT jobs.id, kind, game_id, payload_json, status, progress, total, error,
                    users.display_name, jobs.created_at, started_at, finished_at
             FROM jobs LEFT JOIN users ON users.id = jobs.requested_by
             ORDER BY jobs.id DESC LIMIT ?1",
        )?;
        statement
            .query_map([limit], |row| {
                Ok(JobSummary {
                    id: row.get(0)?,
                    kind: row.get(1)?,
                    game_id: row.get(2)?,
                    payload: serde_json::from_str(&row.get::<_, String>(3)?)
                        .unwrap_or(serde_json::Value::Null),
                    status: row.get(4)?,
                    progress: row.get(5)?,
                    total: row.get(6)?,
                    error: row.get(7)?,
                    requested_by: row.get(8)?,
                    created_at: row.get(9)?,
                    started_at: row.get(10)?,
                    finished_at: row.get(11)?,
                })
            })?
            .collect()
    }

    pub fn create_human(
        &self,
        username: &str,
        display_name: &str,
        password_hash: &str,
    ) -> rusqlite::Result<UserRecord> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        connection.execute(
            "INSERT INTO users (username, display_name, password_hash, is_bot, created_at)
             VALUES (?1, ?2, ?3, 0, ?4)",
            params![username, display_name, password_hash, now()],
        )?;
        Self::user_by_id_on(&connection, connection.last_insert_rowid())?
            .ok_or_else(|| rusqlite::Error::QueryReturnedNoRows)
    }

    /// Creates or refreshes a bot account. A new account starts at `initial_rating`; an
    /// existing one is reseeded only while it has no rated games, so earned ratings stay.
    pub fn ensure_bot(
        &self,
        username: &str,
        display_name: &str,
        initial_rating: i32,
    ) -> rusqlite::Result<UserRecord> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        connection.execute(
            "INSERT INTO users (username, display_name, is_bot, rating, created_at)
             VALUES (?1, ?2, 1, ?3, ?4)
             ON CONFLICT(username) DO UPDATE SET
                 display_name = excluded.display_name,
                 is_bot = 1,
                 rating = CASE WHEN users.games_played = 0 THEN excluded.rating ELSE users.rating END",
            params![username, display_name, initial_rating, now()],
        )?;
        Self::auth_by_username_on(&connection, username)?
            .map(|record| record.user)
            .ok_or(rusqlite::Error::QueryReturnedNoRows)
    }

    pub fn auth_by_username(&self, username: &str) -> rusqlite::Result<Option<AuthRecord>> {
        Self::auth_by_username_on(
            &self.connection.lock().expect("database mutex poisoned"),
            username,
        )
    }

    fn auth_by_username_on(
        connection: &Connection,
        username: &str,
    ) -> rusqlite::Result<Option<AuthRecord>> {
        connection
            .query_row(
                "SELECT id, username, display_name, is_bot, rating, games_played, password_hash
                 FROM users WHERE username = ?1",
                [username],
                |row| {
                    Ok(AuthRecord {
                        user: user_from_row(row)?,
                        password_hash: row.get(6)?,
                    })
                },
            )
            .optional()
    }

    fn user_by_id_on(connection: &Connection, id: i64) -> rusqlite::Result<Option<UserRecord>> {
        connection
            .query_row(
                "SELECT id, username, display_name, is_bot, rating, games_played
                 FROM users WHERE id = ?1",
                [id],
                user_from_row,
            )
            .optional()
    }

    pub fn create_session(&self, user_id: i64, token: &str) -> rusqlite::Result<()> {
        self.connection
            .lock()
            .expect("database mutex poisoned")
            .execute(
                "INSERT INTO sessions (token, user_id, created_at) VALUES (?1, ?2, ?3)",
                params![token, user_id, now()],
            )?;
        Ok(())
    }

    pub fn delete_session(&self, token: &str) -> rusqlite::Result<()> {
        self.connection
            .lock()
            .expect("database mutex poisoned")
            .execute("DELETE FROM sessions WHERE token = ?1", [token])?;
        Ok(())
    }

    pub fn user_for_session(&self, token: &str) -> rusqlite::Result<Option<UserRecord>> {
        self.connection
            .lock()
            .expect("database mutex poisoned")
            .query_row(
                "SELECT u.id, u.username, u.display_name, u.is_bot, u.rating, u.games_played
                 FROM sessions s JOIN users u ON u.id = s.user_id WHERE s.token = ?1",
                [token],
                user_from_row,
            )
            .optional()
    }

    pub fn leaderboard(&self) -> rusqlite::Result<Vec<UserRecord>> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        let mut statement = connection.prepare(
            "SELECT id, username, display_name, is_bot, rating, games_played
             FROM users ORDER BY rating DESC, games_played DESC, username LIMIT 100",
        )?;
        statement.query_map([], user_from_row)?.collect()
    }

    pub fn create_game(
        &self,
        game: &Game,
        attacker_id: i64,
        defender_id: i64,
    ) -> Result<StoredGame, Box<dyn std::error::Error>> {
        let ruleset = game.ruleset();
        let state_json = serde_json::to_string(game)?;
        let timestamp = now();
        let connection = self.connection.lock().expect("database mutex poisoned");
        connection.execute(
            "INSERT INTO games
             (ruleset, status, attacker_id, defender_id, state_json, created_at, updated_at)
             VALUES (?1, 'active', ?2, ?3, ?4, ?5, ?5)",
            params![
                ruleset_name(ruleset),
                attacker_id,
                defender_id,
                state_json,
                timestamp
            ],
        )?;
        Self::game_by_id_on(&connection, connection.last_insert_rowid())?
            .ok_or_else(|| rusqlite::Error::QueryReturnedNoRows.into())
    }

    pub fn game_by_id(&self, id: i64) -> Result<Option<StoredGame>, Box<dyn std::error::Error>> {
        Self::game_by_id_on(
            &self.connection.lock().expect("database mutex poisoned"),
            id,
        )
    }

    fn game_by_id_on(
        connection: &Connection,
        id: i64,
    ) -> Result<Option<StoredGame>, Box<dyn std::error::Error>> {
        let raw = connection
            .query_row(
                "SELECT id, ruleset, status, attacker_id, defender_id, winner_id,
                        outcome_reason, state_json, version, created_at, updated_at, finished_at
                 FROM games WHERE id = ?1",
                [id],
                |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, i64>(3)?,
                        row.get::<_, i64>(4)?,
                        row.get::<_, Option<i64>>(5)?,
                        row.get::<_, Option<String>>(6)?,
                        row.get::<_, String>(7)?,
                        row.get::<_, i64>(8)?,
                        row.get::<_, i64>(9)?,
                        row.get::<_, i64>(10)?,
                        row.get::<_, Option<i64>>(11)?,
                    ))
                },
            )
            .optional()?;
        let Some(raw) = raw else { return Ok(None) };
        let ruleset = parse_ruleset(&raw.1)?;
        let game = serde_json::from_str(&raw.7)?;
        let attacker =
            Self::user_by_id_on(connection, raw.3)?.ok_or(rusqlite::Error::QueryReturnedNoRows)?;
        let defender =
            Self::user_by_id_on(connection, raw.4)?.ok_or(rusqlite::Error::QueryReturnedNoRows)?;
        Ok(Some(StoredGame {
            id: raw.0,
            ruleset,
            status: raw.2,
            attacker,
            defender,
            winner_id: raw.5,
            outcome_reason: raw.6,
            game,
            version: raw.8,
            created_at: raw.9,
            updated_at: raw.10,
            finished_at: raw.11,
        }))
    }

    pub fn games_for_user(
        &self,
        user_id: i64,
    ) -> Result<Vec<GameSummary>, Box<dyn std::error::Error>> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        let mut statement = connection.prepare(
            "SELECT id FROM games WHERE attacker_id = ?1 OR defender_id = ?1
             ORDER BY updated_at DESC LIMIT 100",
        )?;
        let ids: Vec<i64> = statement
            .query_map([user_id], |row| row.get(0))?
            .collect::<Result<_, _>>()?;
        ids.into_iter()
            .map(|id| {
                let game = Self::game_by_id_on(&connection, id)?
                    .ok_or(rusqlite::Error::QueryReturnedNoRows)?;
                Ok(GameSummary {
                    analysis_status: Self::analysis_status_on(&connection, id)?,
                    ..game.summary()
                })
            })
            .collect()
    }

    fn analysis_status_on(
        connection: &Connection,
        game_id: i64,
    ) -> rusqlite::Result<Option<String>> {
        connection
            .query_row(
                "SELECT status FROM jobs WHERE game_id = ?1 AND kind = 'analysis'
                 ORDER BY status = 'done' DESC, id DESC LIMIT 1",
                [game_id],
                |row| row.get(0),
            )
            .optional()
    }

    /// Every recorded action of a game in order, with the state after it.
    pub fn action_states(
        &self,
        game_id: i64,
    ) -> Result<Vec<ActionState>, Box<dyn std::error::Error>> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        let mut statement = connection.prepare(
            "SELECT sequence, action_json, state_json FROM moves
             WHERE game_id = ?1 ORDER BY sequence",
        )?;
        let raw: Vec<(i64, String, String)> = statement
            .query_map([game_id], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?
            .collect::<Result<_, _>>()?;
        raw.into_iter()
            .map(|(sequence, action, state)| {
                Ok(ActionState {
                    sequence,
                    action: serde_json::from_str(&action)?,
                    state: serde_json::from_str(&state)?,
                })
            })
            .collect()
    }

    /// Queues a job, or returns the job already holding `dedupe_key`. A failed job with
    /// that key is reset and queued again; a queued, running, or finished one is kept.
    pub fn enqueue_job(
        &self,
        kind: &str,
        game_id: Option<i64>,
        dedupe_key: &str,
        payload: &serde_json::Value,
        requested_by: Option<i64>,
    ) -> Result<Job, Box<dyn std::error::Error>> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        connection.execute(
            "INSERT INTO jobs (kind, game_id, dedupe_key, payload_json, requested_by, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(dedupe_key) DO UPDATE SET
                 status = 'queued', progress = 0, total = 0, result_json = NULL, error = NULL,
                 payload_json = excluded.payload_json, requested_by = excluded.requested_by,
                 created_at = excluded.created_at, started_at = NULL, finished_at = NULL
             WHERE jobs.status = 'failed'",
            params![
                kind,
                game_id,
                dedupe_key,
                serde_json::to_string(payload)?,
                requested_by,
                now()
            ],
        )?;
        connection.query_row(
            &format!("SELECT {JOB_COLUMNS} FROM jobs WHERE dedupe_key = ?1"),
            [dedupe_key],
            job_from_row,
        )?
    }

    /// Queues a job of `kind` only if no other job of that kind is queued or running,
    /// checked and inserted in one statement so two callers can't both queue one.
    /// Returns the new job, or `None` when one was already pending.
    pub fn enqueue_exclusive_job(
        &self,
        kind: &str,
        dedupe_key: &str,
        payload: &serde_json::Value,
        requested_by: Option<i64>,
    ) -> Result<Option<Job>, Box<dyn std::error::Error>> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        let job = connection
            .query_row(
                &format!(
                    "INSERT INTO jobs (kind, dedupe_key, payload_json, requested_by, created_at)
                     SELECT ?1, ?2, ?3, ?4, ?5
                     WHERE NOT EXISTS (SELECT 1 FROM jobs
                                       WHERE kind = ?1 AND status IN ('queued', 'running'))
                     RETURNING {JOB_COLUMNS}"
                ),
                params![
                    kind,
                    dedupe_key,
                    serde_json::to_string(payload)?,
                    requested_by,
                    now()
                ],
                job_from_row,
            )
            .optional()?;
        job.transpose()
    }

    /// Takes the oldest queued job of `kind` and marks it running.
    pub fn claim_next_job(&self, kind: &str) -> Result<Option<Job>, Box<dyn std::error::Error>> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        let job = connection
            .query_row(
                &format!(
                    "UPDATE jobs SET status = 'running', started_at = ?1
                     WHERE id = (SELECT id FROM jobs WHERE status = 'queued' AND kind = ?2
                                 ORDER BY id LIMIT 1)
                     RETURNING {JOB_COLUMNS}"
                ),
                params![now(), kind],
                job_from_row,
            )
            .optional()?;
        job.transpose()
    }

    /// Saves a running job's partial result, so it can resume after a restart.
    pub fn job_checkpoint(
        &self,
        id: i64,
        result: &serde_json::Value,
        progress: i64,
        total: i64,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.connection
            .lock()
            .expect("database mutex poisoned")
            .execute(
                "UPDATE jobs SET result_json = ?1, progress = ?2, total = ?3 WHERE id = ?4",
                params![serde_json::to_string(result)?, progress, total, id],
            )?;
        Ok(())
    }

    pub fn job_progress(&self, id: i64, progress: i64, total: i64) -> rusqlite::Result<()> {
        self.connection
            .lock()
            .expect("database mutex poisoned")
            .execute(
                "UPDATE jobs SET progress = ?1, total = ?2 WHERE id = ?3",
                params![progress, total, id],
            )
            .map(|_| ())
    }

    pub fn finish_job(
        &self,
        id: i64,
        result: &serde_json::Value,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.connection
            .lock()
            .expect("database mutex poisoned")
            .execute(
                "UPDATE jobs SET status = 'done', result_json = ?1, progress = total,
                                 finished_at = ?2 WHERE id = ?3",
                params![serde_json::to_string(result)?, now(), id],
            )?;
        Ok(())
    }

    pub fn fail_job(&self, id: i64, error: &str) -> rusqlite::Result<()> {
        self.connection
            .lock()
            .expect("database mutex poisoned")
            .execute(
                "UPDATE jobs SET status = 'failed', error = ?1, finished_at = ?2 WHERE id = ?3",
                params![error, now(), id],
            )
            .map(|_| ())
    }

    pub fn jobs_for_game(
        &self,
        game_id: i64,
        kind: &str,
    ) -> Result<Vec<Job>, Box<dyn std::error::Error>> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        let mut statement = connection.prepare(&format!(
            "SELECT {JOB_COLUMNS} FROM jobs WHERE game_id = ?1 AND kind = ?2 ORDER BY id"
        ))?;
        let jobs = statement
            .query_map(params![game_id, kind], job_from_row)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        jobs.into_iter().collect()
    }

    /// The most recent recorded position with no staged moves, and the move sequence
    /// that produced it. `None` means no action has completed a turn yet.
    pub fn latest_submitted_state(
        &self,
        game_id: i64,
    ) -> Result<Option<(i64, Game)>, Box<dyn std::error::Error>> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        let mut statement = connection.prepare(
            "SELECT sequence, state_json FROM moves WHERE game_id = ?1 ORDER BY sequence DESC",
        )?;
        let mut rows = statement.query([game_id])?;
        // A 5D turn stages only a handful of moves, so this stops within a few rows.
        while let Some(row) = rows.next()? {
            let game: Game = serde_json::from_str(&row.get::<_, String>(1)?)?;
            if !game.has_staged_moves() {
                return Ok(Some((row.get(0)?, game)));
            }
        }
        Ok(None)
    }

    pub fn moves_for_game(
        &self,
        game_id: i64,
    ) -> Result<Vec<MoveRecord>, Box<dyn std::error::Error>> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        Self::moves_for_game_on(&connection, game_id)
    }

    fn moves_for_game_on(
        connection: &Connection,
        game_id: i64,
    ) -> Result<Vec<MoveRecord>, Box<dyn std::error::Error>> {
        let mut statement = connection.prepare(
            "SELECT sequence, actor_id, action_json, created_at FROM moves
             WHERE game_id = ?1 ORDER BY sequence",
        )?;
        let raw: Vec<(i64, i64, String, i64)> = statement
            .query_map([game_id], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
            })?
            .collect::<Result<_, _>>()?;
        raw.into_iter()
            .map(|(sequence, actor_id, action_json, created_at)| {
                Ok(MoveRecord {
                    sequence,
                    actor: Self::user_by_id_on(connection, actor_id)?
                        .ok_or(rusqlite::Error::QueryReturnedNoRows)?,
                    action: serde_json::from_str(&action_json)?,
                    created_at,
                })
            })
            .collect()
    }

    pub fn create_bug_report(
        &self,
        game_id: i64,
        reporter_id: i64,
        expected_version: i64,
        expected_behavior: &str,
        actual_behavior: &str,
        server_version: &str,
    ) -> Result<Option<BugReport>, Box<dyn std::error::Error>> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        let game = Self::game_by_id_on(&connection, game_id)?
            .ok_or(rusqlite::Error::QueryReturnedNoRows)?;
        if game.version != expected_version {
            return Ok(None);
        }
        let history = Self::diagnostic_history_for_game_on(&connection, game_id)?;
        let timestamp = now();
        connection.execute(
            "INSERT INTO bug_reports
             (game_id, reporter_id, game_version, expected_behavior, actual_behavior,
              game_summary_json, game_state_json, history_json, server_version, status,
              created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 'unresolved', ?10)",
            params![
                game_id,
                reporter_id,
                game.version,
                expected_behavior,
                actual_behavior,
                serde_json::to_string(&game.summary())?,
                serde_json::to_string(&game.game)?,
                serde_json::to_string(&history)?,
                server_version,
                timestamp,
            ],
        )?;
        Self::bug_report_by_id_on(&connection, connection.last_insert_rowid())
    }

    fn diagnostic_history_for_game_on(
        connection: &Connection,
        game_id: i64,
    ) -> Result<Vec<DiagnosticMoveRecord>, Box<dyn std::error::Error>> {
        let mut statement = connection.prepare(
            "SELECT sequence, actor_id, action_json, state_json, created_at FROM moves
             WHERE game_id = ?1 ORDER BY sequence",
        )?;
        let raw: Vec<(i64, i64, String, String, i64)> = statement
            .query_map([game_id], |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                ))
            })?
            .collect::<Result<_, _>>()?;
        raw.into_iter()
            .map(
                |(sequence, actor_id, action_json, state_json, created_at)| {
                    Ok(DiagnosticMoveRecord {
                        sequence,
                        actor: Self::user_by_id_on(connection, actor_id)?
                            .ok_or(rusqlite::Error::QueryReturnedNoRows)?,
                        action: serde_json::from_str(&action_json)?,
                        state: serde_json::from_str(&state_json)?,
                        created_at,
                    })
                },
            )
            .collect()
    }

    pub fn unresolved_bug_reports(&self) -> Result<Vec<BugReport>, Box<dyn std::error::Error>> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        let mut statement = connection.prepare(
            "SELECT id FROM bug_reports WHERE status = 'unresolved' ORDER BY created_at, id",
        )?;
        let ids: Vec<i64> = statement
            .query_map([], |row| row.get(0))?
            .collect::<Result<_, _>>()?;
        ids.into_iter()
            .map(|id| {
                Self::bug_report_by_id_on(&connection, id)?
                    .ok_or_else(|| rusqlite::Error::QueryReturnedNoRows.into())
            })
            .collect()
    }

    pub fn bug_report(&self, id: i64) -> Result<Option<BugReport>, Box<dyn std::error::Error>> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        Self::bug_report_by_id_on(&connection, id)
    }

    pub fn close_bug_report(
        &self,
        id: i64,
    ) -> Result<Option<BugReport>, Box<dyn std::error::Error>> {
        let connection = self.connection.lock().expect("database mutex poisoned");
        let changed = connection.execute(
            "UPDATE bug_reports SET status = 'closed', closed_at = COALESCE(closed_at, ?1)
             WHERE id = ?2",
            params![now(), id],
        )?;
        if changed == 0 {
            return Ok(None);
        }
        Self::bug_report_by_id_on(&connection, id)
    }

    fn bug_report_by_id_on(
        connection: &Connection,
        id: i64,
    ) -> Result<Option<BugReport>, Box<dyn std::error::Error>> {
        type RawBugReport = (
            i64,
            i64,
            i64,
            i64,
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            i64,
            Option<i64>,
        );
        let raw: Option<RawBugReport> = connection
            .query_row(
                "SELECT id, game_id, reporter_id, game_version, expected_behavior,
                        actual_behavior, game_summary_json, game_state_json, history_json,
                        server_version, status, created_at, closed_at
                 FROM bug_reports WHERE id = ?1",
                [id],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                        row.get(5)?,
                        row.get(6)?,
                        row.get(7)?,
                        row.get(8)?,
                        row.get(9)?,
                        row.get(10)?,
                        row.get(11)?,
                        row.get(12)?,
                    ))
                },
            )
            .optional()?;
        let Some(raw) = raw else { return Ok(None) };
        Ok(Some(BugReport {
            id: raw.0,
            game_id: raw.1,
            reporter: Self::user_by_id_on(connection, raw.2)?
                .ok_or(rusqlite::Error::QueryReturnedNoRows)?,
            game_version: raw.3,
            expected_behavior: raw.4,
            actual_behavior: raw.5,
            game_summary: serde_json::from_str(&raw.6)?,
            game_state: serde_json::from_str(&raw.7)?,
            history: serde_json::from_str(&raw.8)?,
            server_version: raw.9,
            status: raw.10,
            created_at: raw.11,
            closed_at: raw.12,
        }))
    }

    pub fn save_action(
        &self,
        game_id: i64,
        expected_version: i64,
        actor_id: i64,
        action_json: &str,
        game: &Game,
    ) -> Result<i64, Box<dyn std::error::Error>> {
        let state_json = serde_json::to_string(game)?;
        let timestamp = now();
        let mut connection = self.connection.lock().expect("database mutex poisoned");
        let transaction = connection.transaction()?;
        let changed = transaction.execute(
            "UPDATE games SET state_json = ?1, version = version + 1, updated_at = ?2
             WHERE id = ?3 AND version = ?4 AND status = 'active'",
            params![state_json, timestamp, game_id, expected_version],
        )?;
        if changed == 0 {
            return Err("game changed in another client; reload and retry".into());
        }
        let next_version = expected_version + 1;
        transaction.execute(
            "INSERT INTO moves (game_id, sequence, actor_id, action_json, state_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                game_id,
                next_version,
                actor_id,
                action_json,
                state_json,
                timestamp
            ],
        )?;
        if let Some(outcome) = game.outcome() {
            finish_and_rate(
                &transaction,
                game_id,
                outcome.winner,
                &format!("{:?}", outcome.reason),
                timestamp,
            )?;
        }
        transaction.commit()?;
        Ok(next_version)
    }
}

impl Database {
    /// Ends an active game that has no result on the board (an action limit, a
    /// forfeit, or a result assumed without playing) and rates it like any other.
    pub fn finish_game(
        &self,
        game_id: i64,
        winner: Option<Side>,
        reason: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let timestamp = now();
        let mut connection = self.connection.lock().expect("database mutex poisoned");
        let transaction = connection.transaction()?;
        let changed = transaction.execute(
            "UPDATE games SET version = version + 1, updated_at = ?1
             WHERE id = ?2 AND status = 'active'",
            params![timestamp, game_id],
        )?;
        if changed == 0 {
            return Err("only an active game can be finished".into());
        }
        finish_and_rate(&transaction, game_id, winner, reason, timestamp)?;
        transaction.commit()?;
        Ok(())
    }
}

impl StoredGame {
    /// The position the game started from, before any recorded action.
    pub fn initial_game(&self) -> Game {
        if self.game.uses_reference_rules() {
            Game::new_reference(self.ruleset)
        } else {
            Game::new(self.ruleset)
        }
    }

    pub fn side_user(&self, side: Side) -> &UserRecord {
        match side {
            Side::White => &self.attacker,
            Side::Black => &self.defender,
        }
    }

    pub fn summary(&self) -> GameSummary {
        GameSummary {
            id: self.id,
            ruleset: ruleset_name(self.ruleset).to_owned(),
            status: self.status.clone(),
            white: self.attacker.clone(),
            black: self.defender.clone(),
            winner_id: self.winner_id,
            outcome_reason: self.outcome_reason.clone(),
            version: self.version,
            created_at: self.created_at,
            updated_at: self.updated_at,
            finished_at: self.finished_at,
            analysis_status: None,
        }
    }
}

#[allow(clippy::cast_possible_truncation)] // Elo delta is mathematically bounded to -32..=32.
fn finish_and_rate(
    transaction: &Transaction<'_>,
    game_id: i64,
    winner: Option<Side>,
    reason: &str,
    timestamp: i64,
) -> rusqlite::Result<()> {
    let (attacker_id, defender_id, rated): (i64, i64, bool) = transaction.query_row(
        "SELECT attacker_id, defender_id, rated FROM games WHERE id = ?1",
        [game_id],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    )?;
    if rated {
        return Ok(());
    }
    let attacker_rating: i32 = transaction.query_row(
        "SELECT rating FROM users WHERE id = ?1",
        [attacker_id],
        |row| row.get(0),
    )?;
    let defender_rating: i32 = transaction.query_row(
        "SELECT rating FROM users WHERE id = ?1",
        [defender_id],
        |row| row.get(0),
    )?;
    let expected_attacker =
        1.0 / (1.0 + 10_f64.powf(f64::from(defender_rating - attacker_rating) / 400.0));
    let attacker_score = match winner {
        Some(Side::White) => 1.0,
        Some(Side::Black) => 0.0,
        None => 0.5,
    };
    let delta = (32.0 * (attacker_score - expected_attacker)).round() as i32;
    transaction.execute(
        "UPDATE users SET rating = rating + ?1, games_played = games_played + 1 WHERE id = ?2",
        params![delta, attacker_id],
    )?;
    transaction.execute(
        "UPDATE users SET rating = rating - ?1, games_played = games_played + 1 WHERE id = ?2",
        params![delta, defender_id],
    )?;
    let winner_id = winner.map(|winner| {
        if winner == Side::White {
            attacker_id
        } else {
            defender_id
        }
    });
    transaction.execute(
        "UPDATE games SET status = 'finished', winner_id = ?1, outcome_reason = ?2,
                          rated = 1, finished_at = ?3, updated_at = ?3 WHERE id = ?4",
        params![winner_id, reason, timestamp, game_id],
    )?;
    Ok(())
}

/// Reads a [`JOB_COLUMNS`] row. The outer result is the row read; the inner one parses
/// its JSON columns.
fn job_from_row(
    row: &rusqlite::Row<'_>,
) -> rusqlite::Result<Result<Job, Box<dyn std::error::Error>>> {
    let payload: String = row.get(3)?;
    let result: Option<String> = row.get(7)?;
    let (id, kind, game_id, status) = (row.get(0)?, row.get(1)?, row.get(2)?, row.get(4)?);
    let (progress, total, error) = (row.get(5)?, row.get(6)?, row.get(8)?);
    let (created_at, finished_at) = (row.get(9)?, row.get(10)?);
    Ok((|| {
        Ok(Job {
            id,
            kind,
            game_id,
            payload: serde_json::from_str(&payload)?,
            status,
            progress,
            total,
            result: result.as_deref().map(serde_json::from_str).transpose()?,
            error,
            created_at,
            finished_at,
        })
    })())
}

/// Adds a column introduced after the table was first created. SQLite has no
/// `ADD COLUMN IF NOT EXISTS`, so check the table's columns first.
fn add_column_once(
    connection: &Connection,
    table: &str,
    column: &str,
    definition: &str,
) -> rusqlite::Result<()> {
    let exists: bool = connection.query_row(
        "SELECT EXISTS (SELECT 1 FROM pragma_table_info(?1) WHERE name = ?2)",
        params![table, column],
        |row| row.get(0),
    )?;
    if !exists {
        connection.execute_batch(&format!(
            "ALTER TABLE {table} ADD COLUMN {column} {definition};"
        ))?;
    }
    Ok(())
}

fn user_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<UserRecord> {
    Ok(UserRecord {
        id: row.get(0)?,
        username: row.get(1)?,
        display_name: row.get(2)?,
        is_bot: row.get(3)?,
        rating: row.get(4)?,
        games_played: row.get(5)?,
    })
}

fn ruleset_name(ruleset: Ruleset) -> &'static str {
    match ruleset {
        Ruleset::Standard => "standard",
        Ruleset::Multiverse => "multiverse",
        Ruleset::MultiverseVariant => "multiverse-variant",
    }
}

fn parse_ruleset(value: &str) -> Result<Ruleset, Box<dyn std::error::Error>> {
    match value {
        "standard" | "classic" => Ok(Ruleset::Standard),
        "multiverse" => Ok(Ruleset::Multiverse),
        "multiverse-variant" | "variant" => Ok(Ruleset::MultiverseVariant),
        _ => Err(format!("unknown ruleset: {value}").into()),
    }
}

fn now() -> i64 {
    i64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time after Unix epoch")
            .as_secs(),
    )
    .expect("Unix timestamp fits in i64")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn queue_fixture() -> (Database, i64) {
        let database = Database::in_memory().expect("database");
        let user = database
            .create_human("queuer", "Queuer", "hash")
            .expect("user");
        (database, user.id)
    }

    #[test]
    fn enqueue_dedupes_on_its_key_and_requeues_only_failed_jobs() {
        let (database, user) = queue_fixture();
        let payload = serde_json::json!({ "engine": "x" });
        let first = database
            .enqueue_job("analysis", None, "k", &payload, Some(user))
            .unwrap();
        assert_eq!(first.status, "queued");
        let again = database
            .enqueue_job("analysis", None, "k", &payload, Some(user))
            .unwrap();
        assert_eq!(again.id, first.id);

        let claimed = database
            .claim_next_job("analysis")
            .unwrap()
            .expect("claimed");
        database
            .finish_job(claimed.id, &serde_json::json!(1))
            .unwrap();
        let done = database
            .enqueue_job("analysis", None, "k", &payload, Some(user))
            .unwrap();
        assert_eq!(done.status, "done", "finished jobs are not repeated");

        let other = database
            .enqueue_job("analysis", None, "other", &payload, Some(user))
            .unwrap();
        database
            .claim_next_job("analysis")
            .unwrap()
            .expect("claimed");
        database.fail_job(other.id, "boom").unwrap();
        let retried = database
            .enqueue_job("analysis", None, "other", &payload, Some(user))
            .unwrap();
        assert_eq!(retried.id, other.id);
        assert_eq!(retried.status, "queued");
        assert_eq!(retried.error, None);
    }

    #[test]
    fn exclusive_jobs_wait_for_the_previous_one_of_their_kind() {
        let (database, user) = queue_fixture();
        let payload = serde_json::json!({});
        let first = database
            .enqueue_exclusive_job("tournament", "t1", &payload, None)
            .unwrap()
            .expect("nothing pending yet");
        assert!(
            database
                .enqueue_exclusive_job("tournament", "t2", &payload, None)
                .unwrap()
                .is_none(),
            "queued"
        );
        // Another kind is unaffected.
        database
            .enqueue_job("analysis", None, "a", &payload, Some(user))
            .unwrap();
        let running = database
            .claim_next_job("tournament")
            .unwrap()
            .expect("claimed");
        assert_eq!(running.id, first.id);
        assert!(
            database
                .enqueue_exclusive_job("tournament", "t3", &payload, None)
                .unwrap()
                .is_none(),
            "running"
        );
        database.fail_job(first.id, "boom").unwrap();
        let next = database
            .enqueue_exclusive_job("tournament", "t4", &payload, Some(user))
            .unwrap()
            .expect("the previous run ended");
        assert_eq!(next.status, "queued");
    }

    #[test]
    fn claims_are_first_in_first_out_and_running_jobs_survive_a_restart() {
        let (database, user) = queue_fixture();
        let payload = serde_json::json!({});
        let first = database
            .enqueue_job("analysis", None, "a", &payload, Some(user))
            .unwrap();
        let second = database
            .enqueue_job("analysis", None, "b", &payload, Some(user))
            .unwrap();
        let claimed = database
            .claim_next_job("analysis")
            .unwrap()
            .expect("claimed");
        assert_eq!(claimed.id, first.id);
        assert_eq!(claimed.status, "running");
        assert_eq!(
            database
                .claim_next_job("analysis")
                .unwrap()
                .expect("claimed")
                .id,
            second.id
        );
        assert!(database.claim_next_job("analysis").unwrap().is_none());

        database.migrate().expect("restart");
        assert_eq!(
            database
                .claim_next_job("analysis")
                .unwrap()
                .expect("requeued")
                .id,
            first.id
        );
    }

    #[test]
    fn admin_grants_apply_to_named_humans_and_survive_migration() {
        let (database, user) = queue_fixture();
        let bot = database.ensure_bot("bot-x", "X", 1500).unwrap();
        assert!(!database.is_admin(user).unwrap());
        let granted = database
            .grant_admins(&["queuer".to_owned(), "bot-x".to_owned(), "nobody".to_owned()])
            .unwrap();
        assert_eq!(granted, 1, "bots and unknown names are skipped");
        assert!(database.is_admin(user).unwrap());
        assert!(!database.is_admin(bot.id).unwrap());
        database.migrate().expect("migration is idempotent");
        assert!(database.is_admin(user).unwrap());
    }

    #[test]
    fn raven_is_renamed_to_bobby_fissure_keeping_its_account() {
        let database = Database::in_memory().expect("database");
        let raven = database
            .ensure_bot("bot-raven", "Raven (baseline)", 1500)
            .expect("legacy bot");
        database
            .connection
            .lock()
            .unwrap()
            .execute("UPDATE users SET rating = 1234 WHERE id = ?1", [raven.id])
            .unwrap();
        database.migrate().expect("first migration");
        database.migrate().expect("migration is idempotent");
        let renamed = database
            .auth_by_username("bot-bobby-fissure")
            .unwrap()
            .expect("renamed account")
            .user;
        assert_eq!(renamed.id, raven.id);
        assert_eq!(renamed.rating, 1234);
        assert_eq!(renamed.display_name, "Bobby Fissure");
        assert!(database.auth_by_username("bot-raven").unwrap().is_none());
    }

    #[test]
    fn chronofish_cpu_is_renamed_to_chronofish_keeping_its_account() {
        let database = Database::in_memory().expect("database");
        let cpu = database
            .ensure_bot("bot-chronofish-cpu", "Chronofish CPU", 1500)
            .expect("legacy bot");
        database.migrate().expect("migration");
        database.migrate().expect("migration is idempotent");
        let renamed = database
            .auth_by_username("bot-chronofish")
            .unwrap()
            .expect("renamed account")
            .user;
        assert_eq!(renamed.id, cpu.id);
        assert_eq!(renamed.display_name, "Chronofish");
        assert!(
            database
                .auth_by_username("bot-chronofish-cpu")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn finished_game_is_historicized_and_rates_both_accounts_once() {
        let database = Database::in_memory().expect("database");
        let attacker = database
            .create_human("attacker", "Attacker", "hash")
            .expect("attacker");
        let defender = database
            .create_human("defender", "Defender", "hash")
            .expect("defender");
        let stored = database
            .create_game(&Game::new(Ruleset::Standard), attacker.id, defender.id)
            .expect("game");

        let mut game = Game::new(Ruleset::Standard);
        game.concede(Side::White).expect("concession");
        database
            .save_action(stored.id, 0, defender.id, r#"{"type":"move"}"#, &game)
            .expect("save outcome");

        let finished = database
            .game_by_id(stored.id)
            .expect("query")
            .expect("game exists");
        assert_eq!(finished.status, "finished");
        assert_eq!(finished.winner_id, Some(defender.id));
        assert_eq!(
            database
                .auth_by_username("attacker")
                .expect("query")
                .expect("user")
                .user
                .rating,
            1484
        );
        assert_eq!(
            database
                .auth_by_username("defender")
                .expect("query")
                .expect("user")
                .user
                .rating,
            1516
        );
        assert_eq!(
            database.moves_for_game(stored.id).expect("history").len(),
            1
        );
    }

    #[test]
    fn bot_seed_ratings_apply_until_the_first_rated_game() {
        let database = Database::in_memory().expect("database");
        let bot = database.ensure_bot("bot-seeded", "Seeded", 1500).unwrap();
        assert_eq!(bot.rating, 1500);
        let reseeded = database.ensure_bot("bot-seeded", "Seeded", 1263).unwrap();
        assert_eq!(reseeded.rating, 1263);
        database
            .connection
            .lock()
            .unwrap()
            .execute(
                "UPDATE users SET rating = 1300, games_played = 1 WHERE id = ?1",
                [bot.id],
            )
            .unwrap();
        let kept = database.ensure_bot("bot-seeded", "Seeded", 900).unwrap();
        assert_eq!((kept.id, kept.rating), (bot.id, 1300));
    }

    #[test]
    fn bot_accounts_are_normal_rated_users_without_passwords() {
        let database = Database::in_memory().expect("database");
        let bot = database
            .ensure_bot("bot-test", "Test bot", 1500)
            .expect("bot account");
        let human = database
            .create_human("human", "Human", "hash")
            .expect("human account");
        let auth = database
            .auth_by_username("bot-test")
            .expect("query")
            .expect("bot");
        assert!(bot.is_bot);
        assert_eq!(bot.rating, 1500);
        assert!(auth.password_hash.is_none());

        let stored = database
            .create_game(&Game::new(Ruleset::Standard), human.id, bot.id)
            .expect("game");
        let mut won = Game::new(Ruleset::Standard);
        won.concede(Side::White).expect("concession");
        database
            .save_action(stored.id, 0, bot.id, r#"{"type":"move"}"#, &won)
            .expect("save bot win");

        let rated_bot = database
            .auth_by_username("bot-test")
            .expect("query")
            .expect("bot")
            .user;
        assert_eq!(rated_bot.rating, 1516);
        assert_eq!(rated_bot.games_played, 1);
    }
}
