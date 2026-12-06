//! The nightly bot tournament: every loaded bot plays every other once in each ruleset
//! both support, one game at a time, as rated games between the bot accounts.
//!
//! The Deep Blueshift levels are one engine with rising node budgets, so they form a
//! ladder. Against each opponent the weakest level plays first; once a level wins,
//! the stronger levels are credited with a win without playing, which spares most of
//! the slow Hard and Max games. A draw or loss sends the next level up to play.

use chronofish_classic::BlueshiftLevel;
use chronofish_core::{Game, Ruleset, Side};
use serde::{Deserialize, Serialize};

use crate::api::AppState;
use crate::db::{Job, StoredGame};
use crate::jobs::TOURNAMENT;

/// Actions before an unfinished game is adjudicated, as in the benchmark tournaments.
const ACTION_LIMIT: i64 = 160;
/// At the action limit, the side ahead by this many centipawns wins; else it's a draw.
const ADJUDICATE_CENTIPAWNS: i32 = 400;
/// Rulesets in the order they're played.
const RULESETS: [Ruleset; 3] = [
    Ruleset::Multiverse,
    Ruleset::MultiverseVariant,
    Ruleset::Standard,
];
/// The Blueshift ladder, weakest first.
const LADDER: [BlueshiftLevel; 4] = [
    BlueshiftLevel::Easy,
    BlueshiftLevel::Medium,
    BlueshiftLevel::Hard,
    BlueshiftLevel::Max,
];
/// Outcome reason for a ladder result credited without playing.
pub(crate) const ASSUMED: &str = "LadderAssumed";

#[derive(Debug, Deserialize, Serialize)]
struct Payload {
    /// Days since the Unix epoch; alternates which bot of a pair plays White.
    day: u64,
}

/// One pairing's result, kept in the job so a restarted tournament resumes.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Played {
    pub ruleset: Ruleset,
    pub white: i64,
    pub black: i64,
    pub game_id: i64,
    pub winner: Option<i64>,
    pub reason: String,
}

#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct Progress {
    played: Vec<Played>,
    /// The game in progress, finished rather than replayed after a restart.
    current_game: Option<i64>,
}

/// The pairings of one ruleset: plain games, then ladders of Blueshift levels.
#[derive(Debug, PartialEq, Eq)]
enum Task {
    Single(i64, i64),
    /// An opponent, then the ladder rungs that face it in order.
    Ladder(i64, Vec<i64>),
}

/// Queues a tournament for `day` unless one is already queued or running.
/// `requested_by` is the administrator who asked for it; none when scheduled.
pub(crate) fn enqueue(
    state: &AppState,
    day: u64,
    requested_by: Option<i64>,
) -> Result<bool, Box<dyn std::error::Error>> {
    // One tournament at a time: if the previous run is still queued or running (a
    // long night, or one an administrator started), this one isn't queued at all.
    // The key is unique per run so an earlier finished run never blocks this one.
    let queued = state.database.enqueue_exclusive_job(
        TOURNAMENT,
        &format!("tournament:{day}:{}", uuid::Uuid::new_v4()),
        &serde_json::to_value(Payload { day })?,
        requested_by,
    )?;
    if queued.is_none() {
        return Ok(false);
    }
    state.jobs.notify();
    Ok(true)
}

/// Splits the bots playing `ruleset` into plain pairings and ladders. `ladder` lists
/// the Blueshift accounts, weakest first.
fn plan(bots: &[i64], ladder: &[i64]) -> Vec<Task> {
    let rungs: Vec<i64> = ladder
        .iter()
        .copied()
        .filter(|id| bots.contains(id))
        .collect();
    let others: Vec<i64> = bots
        .iter()
        .copied()
        .filter(|id| !rungs.contains(id))
        .collect();
    let mut tasks = Vec::new();
    for (index, &first) in others.iter().enumerate() {
        for &second in &others[index + 1..] {
            tasks.push(Task::Single(first, second));
        }
    }
    if !rungs.is_empty() {
        for &opponent in &others {
            tasks.push(Task::Ladder(opponent, rungs.clone()));
        }
        // The levels meet each other too: each faces the stronger levels in turn.
        for (index, &opponent) in rungs.iter().enumerate() {
            if index + 1 < rungs.len() {
                tasks.push(Task::Ladder(opponent, rungs[index + 1..].to_vec()));
            }
        }
    }
    tasks
}

fn pairings(task: &Task) -> usize {
    match task {
        Task::Single(..) => 1,
        Task::Ladder(_, rungs) => rungs.len(),
    }
}

/// Who plays White: alternates between pairings and from one night to the next.
fn colours(day: u64, index: usize, first: i64, second: i64) -> (i64, i64) {
    if (day + index as u64).is_multiple_of(2) {
        (first, second)
    } else {
        (second, first)
    }
}

fn same_pair(played: &Played, ruleset: Ruleset, first: i64, second: i64) -> bool {
    played.ruleset == ruleset
        && ((played.white == first && played.black == second)
            || (played.white == second && played.black == first))
}

/// Runs a `tournament` job to the end, resuming from its checkpoint.
pub(crate) fn run_job(state: &AppState, job: &Job) -> Result<serde_json::Value, String> {
    run(state, job, ACTION_LIMIT)
}

fn run(state: &AppState, job: &Job, action_limit: i64) -> Result<serde_json::Value, String> {
    let payload: Payload =
        serde_json::from_value(job.payload.clone()).map_err(|error| error.to_string())?;
    let mut progress: Progress = job
        .result
        .clone()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|error| error.to_string())?
        .unwrap_or_default();
    let ladder = ladder_ids(state)?;
    let mut bots: Vec<i64> = state.bots.keys().copied().collect();
    bots.sort_unstable();
    let schedule: Vec<(Ruleset, Vec<Task>)> = RULESETS
        .into_iter()
        .map(|ruleset| {
            let players: Vec<i64> = bots
                .iter()
                .copied()
                .filter(|id| state.bots[id].supported_rulesets.contains(&ruleset))
                .collect();
            let tasks = plan(&players, &ladder)
                .into_iter()
                .filter_map(|task| compatible_task(task, |a, b| compatible(state, a, b)))
                .collect();
            (ruleset, tasks)
        })
        .collect();
    let total: usize = schedule
        .iter()
        .flat_map(|(_, tasks)| tasks.iter().map(pairings))
        .sum();
    retire_unscheduled(state, &mut progress, &schedule)?;
    let mut tournament = Tournament {
        state,
        job: job.id,
        day: payload.day,
        total: i64::try_from(total).unwrap_or(i64::MAX),
        index: 0,
        action_limit,
    };
    for (ruleset, tasks) in &schedule {
        for task in tasks {
            match task {
                Task::Single(first, second) => {
                    tournament.pairing(&mut progress, *ruleset, *first, *second, false)?;
                }
                Task::Ladder(opponent, rungs) => {
                    let mut beaten = false;
                    for &rung in rungs {
                        let result =
                            tournament.pairing(&mut progress, *ruleset, rung, *opponent, beaten)?;
                        beaten |= result.winner == Some(rung);
                    }
                }
            }
        }
    }
    serde_json::to_value(&progress).map_err(|error| error.to_string())
}

/// Whether two bots can meet: a bot that requires reference rules can only face one
/// that can play them.
fn compatible(state: &AppState, first: i64, second: i64) -> bool {
    let (first, second) = (&state.bots[&first], &state.bots[&second]);
    (second.reference_capable || !first.reference_rules)
        && (first.reference_capable || !second.reference_rules)
}

/// The task without the pairings that can't be played; none if nothing is left.
fn compatible_task(task: Task, compatible: impl Fn(i64, i64) -> bool) -> Option<Task> {
    match task {
        Task::Single(first, second) => compatible(first, second).then_some(task),
        Task::Ladder(opponent, rungs) => {
            let rungs: Vec<i64> = rungs
                .into_iter()
                .filter(|&rung| compatible(rung, opponent))
                .collect();
            (!rungs.is_empty()).then_some(Task::Ladder(opponent, rungs))
        }
    }
}

/// Settles a game an earlier run left open whose pairing is no longer scheduled, by
/// the same evaluation as the action limit, so it doesn't stay active forever.
fn retire_unscheduled(
    state: &AppState,
    progress: &mut Progress,
    schedule: &[(Ruleset, Vec<Task>)],
) -> Result<(), String> {
    let Some(id) = progress.current_game else {
        return Ok(());
    };
    let database = &state.database;
    let Some(stored) = database
        .game_by_id(id)
        .map_err(|error| error.to_string())?
        .filter(|stored| stored.status == "active")
    else {
        return Ok(());
    };
    let (white, black) = (stored.attacker.id, stored.defender.id);
    let scheduled = schedule.iter().any(|(ruleset, tasks)| {
        *ruleset == stored.ruleset
            && tasks.iter().any(|task| match task {
                Task::Single(first, second) => {
                    (white, black) == (*first, *second) || (white, black) == (*second, *first)
                }
                Task::Ladder(opponent, rungs) => rungs.iter().any(|rung| {
                    (white, black) == (*rung, *opponent) || (white, black) == (*opponent, *rung)
                }),
            })
    });
    if scheduled {
        return Ok(());
    }
    let (winner, reason) = adjudicate(&stored.game);
    let reason = reason.replace("ActionLimit", "Withdrawn");
    tracing::warn!(game = id, %reason, "tournament game no longer scheduled; adjudicated");
    database
        .finish_game(id, winner, &reason)
        .map_err(|error| error.to_string())?;
    progress.current_game = None;
    Ok(())
}

fn ladder_ids(state: &AppState) -> Result<Vec<i64>, String> {
    let mut ids = Vec::new();
    for level in LADDER {
        let record = state
            .database
            .auth_by_username(level.profile().username)
            .map_err(|error| error.to_string())?;
        if let Some(record) = record.filter(|record| state.bots.contains_key(&record.user.id)) {
            ids.push(record.user.id);
        }
    }
    Ok(ids)
}

struct Tournament<'a> {
    state: &'a AppState,
    job: i64,
    day: u64,
    total: i64,
    /// Pairings visited so far, for alternating colours.
    index: usize,
    /// Actions before an unfinished game is adjudicated.
    action_limit: i64,
}

impl Tournament<'_> {
    /// Plays, or credits without playing when `assume_first_wins`, one pairing, unless
    /// an earlier run of this tournament already recorded it.
    fn pairing(
        &mut self,
        progress: &mut Progress,
        ruleset: Ruleset,
        first: i64,
        second: i64,
        assume_first_wins: bool,
    ) -> Result<Played, String> {
        let index = self.index;
        self.index += 1;
        if let Some(done) = progress
            .played
            .iter()
            .find(|played| same_pair(played, ruleset, first, second))
        {
            return Ok(done.clone());
        }
        let (white, black) = colours(self.day, index, first, second);
        let stored = self.game(progress, ruleset, white, black)?;
        progress.current_game = Some(stored.id);
        self.checkpoint(progress)?;
        let (winner, reason) = if assume_first_wins {
            let side = if first == white {
                Side::White
            } else {
                Side::Black
            };
            self.finish(&stored, Some(side), ASSUMED)?;
            (Some(first), ASSUMED.to_owned())
        } else {
            self.play(stored.clone())?
        };
        let played = Played {
            ruleset,
            white,
            black,
            game_id: stored.id,
            winner,
            reason,
        };
        tracing::info!(?played, "tournament game finished");
        progress.played.push(played.clone());
        progress.current_game = None;
        self.checkpoint(progress)?;
        Ok(played)
    }

    /// The pairing's game: the one an interrupted run left open, or a new one.
    fn game(
        &self,
        progress: &Progress,
        ruleset: Ruleset,
        white: i64,
        black: i64,
    ) -> Result<StoredGame, String> {
        let database = &self.state.database;
        if let Some(id) = progress.current_game {
            let open = database.game_by_id(id).map_err(|error| error.to_string())?;
            if let Some(stored) = open.filter(|stored| {
                stored.status == "active"
                    && stored.attacker.id == white
                    && stored.defender.id == black
                    && stored.ruleset == ruleset
            }) {
                return Ok(stored);
            }
        }
        let reference =
            self.state.bots[&white].reference_rules || self.state.bots[&black].reference_rules;
        let initial = if reference {
            Game::new_reference(ruleset)
        } else {
            Game::new(ruleset)
        };
        database
            .create_game(&initial, white, black)
            .map_err(|error| error.to_string())
    }

    fn checkpoint(&self, progress: &Progress) -> Result<(), String> {
        let value = serde_json::to_value(progress).map_err(|error| error.to_string())?;
        let done = i64::try_from(progress.played.len()).unwrap_or(i64::MAX);
        self.state
            .database
            .job_checkpoint(self.job, &value, done, self.total)
            .map_err(|error| error.to_string())
    }

    fn finish(
        &self,
        stored: &StoredGame,
        winner: Option<Side>,
        reason: &str,
    ) -> Result<(), String> {
        self.state
            .database
            .finish_game(stored.id, winner, reason)
            .map_err(|error| error.to_string())
    }

    /// Plays the game out, one action at a time, and returns the winner's account and
    /// the outcome reason. A bot that fails or plays an illegal action forfeits.
    fn play(&self, mut stored: StoredGame) -> Result<(Option<i64>, String), String> {
        let database = &self.state.database;
        while stored.game.outcome().is_none() && stored.version < self.action_limit {
            let mover = stored.game.turn();
            let actor = stored.side_user(mover).clone();
            let decision = self.state.bots.get(&actor.id).map_or_else(
                || Err("the bot is no longer loaded".to_owned()),
                |bot| {
                    bot.player
                        .lock()
                        .map_err(|_| "bot mutex poisoned".to_owned())?
                        .choose_action(&stored.game)
                },
            );
            let applied = decision.and_then(|decision| {
                stored
                    .game
                    .apply_action(decision.action)
                    .map(|()| decision)
                    .map_err(|error| format!("illegal action: {error}"))
            });
            let decision = match applied {
                Ok(decision) => decision,
                Err(error) => {
                    tracing::warn!(game = stored.id, bot = %actor.username, %error, "forfeit");
                    let winner = opponent(mover);
                    self.finish(&stored, Some(winner), &format!("Forfeit: {error}"))?;
                    return Ok((Some(stored.side_user(winner).id), "Forfeit".to_owned()));
                }
            };
            stored.version = database
                .save_action(
                    stored.id,
                    stored.version,
                    actor.id,
                    &serde_json::to_string(&decision).map_err(|error| error.to_string())?,
                    &stored.game,
                )
                .map_err(|error| error.to_string())?;
        }
        if let Some(outcome) = stored.game.outcome() {
            let winner = outcome.winner.map(|side| stored.side_user(side).id);
            return Ok((winner, format!("{:?}", outcome.reason)));
        }
        let (winner, reason) = adjudicate(&stored.game);
        self.finish(&stored, winner, &reason)?;
        Ok((winner.map(|side| stored.side_user(side).id), reason))
    }
}

const fn opponent(side: Side) -> Side {
    match side {
        Side::White => Side::Black,
        Side::Black => Side::White,
    }
}

/// Scores a game stopped at the action limit by the handcrafted evaluation.
fn adjudicate(game: &Game) -> (Option<Side>, String) {
    let eval = chronofish_classic::eval::evaluate(game);
    let winner = if eval >= ADJUDICATE_CENTIPAWNS {
        Some(Side::White)
    } else if eval <= -ADJUDICATE_CENTIPAWNS {
        Some(Side::Black)
    } else {
        None
    };
    (winner, format!("ActionLimit {eval:+}cp"))
}

/// How many games each night plays and assumes, by ruleset, for logging and tests.
#[cfg(test)]
fn count(played: &[Played]) -> std::collections::HashMap<(Ruleset, bool), usize> {
    let mut counts = std::collections::HashMap::new();
    for game in played {
        *counts
            .entry((game.ruleset, game.reason == ASSUMED))
            .or_default() += 1;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::Database;
    use chronofish_classic::{BobbyFissureBot, DeepBlueshift, Grabablanca};
    use chronofish_core::AiPlayer;

    #[test]
    fn ladders_cover_every_pair_once() {
        // Two plain bots (1, 2) and a three-level ladder (10, 11, 12).
        let tasks = plan(&[1, 2, 10, 11, 12], &[10, 11, 12]);
        assert_eq!(
            tasks,
            [
                Task::Single(1, 2),
                Task::Ladder(1, vec![10, 11, 12]),
                Task::Ladder(2, vec![10, 11, 12]),
                Task::Ladder(10, vec![11, 12]),
                Task::Ladder(11, vec![12]),
            ]
        );
        let bots = 5;
        assert_eq!(
            tasks.iter().map(pairings).sum::<usize>(),
            bots * (bots - 1) / 2
        );
        // A ladder level that doesn't play the ruleset drops out of it.
        assert_eq!(plan(&[1, 11], &[10, 11]), [Task::Ladder(1, vec![11])]);
    }

    #[test]
    fn incompatible_pairings_drop_out_of_their_tasks() {
        // Bot 3 can't meet bot 1.
        let compatible = |a: i64, b: i64| !matches!((a.min(b), a.max(b)), (1, 3));
        assert_eq!(compatible_task(Task::Single(1, 3), compatible), None);
        assert_eq!(
            compatible_task(Task::Single(2, 3), compatible),
            Some(Task::Single(2, 3))
        );
        assert_eq!(
            compatible_task(Task::Ladder(1, vec![2, 3]), compatible),
            Some(Task::Ladder(1, vec![2]))
        );
        assert_eq!(compatible_task(Task::Ladder(3, vec![1]), compatible), None);
    }

    /// Plays its first legal action, with reference-rule needs set per test.
    struct Stub {
        username: &'static str,
        requires: bool,
        capable: bool,
    }

    impl AiPlayer for Stub {
        fn profile(&self) -> chronofish_core::AiProfile {
            chronofish_core::AiProfile {
                username: self.username,
                display_name: self.username,
            }
        }
        fn supports_ruleset(&self, ruleset: Ruleset) -> bool {
            // Like Kairos, a bot that requires reference rules plays only 5D chess.
            !self.requires || ruleset != Ruleset::Standard
        }
        fn requires_reference_rules(&self) -> bool {
            self.requires
        }
        fn supports_reference_rules(&self) -> bool {
            self.capable
        }
        fn choose_action(&mut self, game: &Game) -> Result<chronofish_core::AiDecision, String> {
            let action = *game.legal_actions().first().ok_or("no action")?;
            Ok(chronofish_core::AiDecision {
                action,
                principal_variation: vec![action],
                root_value: None,
            })
        }
    }

    #[test]
    fn a_bot_without_reference_rules_never_meets_one_that_requires_them() {
        let stub = |username, requires, capable| -> Box<dyn AiPlayer> {
            Box::new(Stub {
                username,
                requires,
                capable,
            })
        };
        let state = AppState::new(
            Database::in_memory().expect("database"),
            vec![
                stub("bot-referee", true, true),
                stub("bot-rollouts", false, false),
                stub("bot-plain", false, true),
            ],
        )
        .expect("state");
        let id = |name: &str| {
            state
                .database
                .auth_by_username(name)
                .unwrap()
                .unwrap()
                .user
                .id
        };
        let (referee, rollouts) = (id("bot-referee"), id("bot-rollouts"));
        // An earlier run left the now-unscheduled pairing open mid-game.
        let open = state
            .database
            .create_game(&Game::new_reference(Ruleset::Multiverse), rollouts, referee)
            .unwrap();
        enqueue(&state, 3, None).unwrap();
        let mut job = state.database.claim_next_job(TOURNAMENT).unwrap().unwrap();
        job.result = Some(serde_json::json!({ "played": [], "currentGame": open.id }));

        let progress: Progress = serde_json::from_value(run(&state, &job, 12).unwrap()).unwrap();
        let referee_vs_rollouts = |game: &&Played| {
            [game.white, game.black].contains(&referee)
                && [game.white, game.black].contains(&rollouts)
        };
        assert!(
            !progress
                .played
                .iter()
                .any(|game| referee_vs_rollouts(&game))
        );
        // In each 5D ruleset, two of the three pairings are playable; standard chess
        // has only the two bots without reference rules.
        assert_eq!(progress.played.len(), 2 + 2 + 1);
        let settled = state.database.game_by_id(open.id).unwrap().unwrap();
        assert_eq!(settled.status, "finished");
        assert!(
            settled
                .outcome_reason
                .as_deref()
                .is_some_and(|reason| reason.starts_with("Withdrawn")),
            "{:?}",
            settled.outcome_reason
        );
    }

    #[test]
    fn colours_alternate_by_pairing_and_night() {
        assert_eq!(colours(0, 0, 1, 2), (1, 2));
        assert_eq!(colours(0, 1, 1, 2), (2, 1));
        assert_eq!(colours(1, 0, 1, 2), (2, 1));
    }

    /// Tiny Blueshift budgets under the real ladder accounts, so tests stay quick.
    fn tiny(level: BlueshiftLevel) -> Box<dyn AiPlayer> {
        Box::new(DeepBlueshift::level(level).with_max_nodes(BlueshiftLevel::Tiny.max_nodes()))
    }

    #[test]
    fn a_restart_finishes_the_open_game_instead_of_starting_another() {
        let state = AppState::new(
            Database::in_memory().expect("database"),
            vec![
                Box::new(BobbyFissureBot::default()),
                Box::new(Grabablanca::default()),
            ],
        )
        .expect("state");
        let mut ids: Vec<i64> = state.bots.keys().copied().collect();
        ids.sort_unstable();
        // The first pairing is 5D chess, with colours as the tournament assigns them.
        let (white, black) = colours(7, 0, ids[0], ids[1]);
        let open = state
            .database
            .create_game(&Game::new(Ruleset::Multiverse), white, black)
            .unwrap();
        enqueue(&state, 7, None).unwrap();
        let mut job = state.database.claim_next_job(TOURNAMENT).unwrap().unwrap();
        job.result = Some(serde_json::json!({ "played": [], "currentGame": open.id }));

        let progress: Progress = serde_json::from_value(run(&state, &job, 12).unwrap()).unwrap();
        assert_eq!(progress.played.len(), 3, "one pairing per ruleset");
        assert_eq!(progress.played[0].game_id, open.id);
        assert_eq!(progress.current_game, None);
        let open_now = state.database.game_by_id(open.id).unwrap().unwrap();
        assert_eq!(open_now.status, "finished");
        assert!(
            state.database.game_by_id(open.id + 3).unwrap().is_none(),
            "only the other two rulesets started games"
        );
    }

    #[test]
    fn a_tournament_rates_every_pairing_and_resumes_without_replaying() {
        let state = AppState::new(
            Database::in_memory().expect("database"),
            vec![
                Box::new(BobbyFissureBot::default()),
                Box::new(Grabablanca::default()),
                tiny(BlueshiftLevel::Easy),
                tiny(BlueshiftLevel::Medium),
            ],
        )
        .expect("state");
        assert!(enqueue(&state, 1, None).unwrap());
        assert!(
            !enqueue(&state, 1, None).unwrap(),
            "one tournament at a time"
        );
        let job = state.database.claim_next_job(TOURNAMENT).unwrap().unwrap();
        assert!(
            !enqueue(&state, 1, None).unwrap(),
            "the scheduled run is skipped while the previous one is still running"
        );
        // Short games keep the debug-build test quick; most end by adjudication.
        let result = run(&state, &job, 12).expect("tournament");
        let progress: Progress = serde_json::from_value(result.clone()).unwrap();

        // Four bots, all playing all three rulesets: six pairings each.
        assert_eq!(progress.played.len(), 18);
        let counts = count(&progress.played);
        for ruleset in RULESETS {
            let played = counts.get(&(ruleset, false)).copied().unwrap_or(0);
            let assumed = counts.get(&(ruleset, true)).copied().unwrap_or(0);
            assert_eq!(played + assumed, 6, "{ruleset:?}");
        }
        for game in &progress.played {
            let stored = state.database.game_by_id(game.game_id).unwrap().unwrap();
            assert_eq!(stored.status, "finished", "{game:?}");
            if game.reason == ASSUMED {
                // Only Medium is credited, after Easy beat the same opponent.
                let medium = state
                    .database
                    .auth_by_username(BlueshiftLevel::Medium.profile().username)
                    .unwrap()
                    .unwrap()
                    .user
                    .id;
                assert_eq!(game.winner, Some(medium));
            }
        }
        let rated: i32 = state
            .database
            .leaderboard()
            .unwrap()
            .iter()
            .filter(|user| user.is_bot)
            .map(|user| user.games_played)
            .sum();
        assert_eq!(rated, 36, "both sides of 18 games are rated");

        // Rerunning from the finished checkpoint replays nothing.
        let mut again = job.clone();
        again.result = Some(result);
        let rerun: Progress = serde_json::from_value(run(&state, &again, 12).unwrap()).unwrap();
        assert_eq!(rerun.played, progress.played);

        // Once it has finished, another tournament can be queued the same day.
        state
            .database
            .finish_job(job.id, &serde_json::json!(null))
            .unwrap();
        assert!(enqueue(&state, 1, None).unwrap());
        let next = state.database.claim_next_job(TOURNAMENT).unwrap().unwrap();
        assert_ne!(next.id, job.id);
    }
}
