//! Engine review of a finished game: every played action is scored by an engine and
//! rated blunder, neutral, good or brilliant, like the game reviews on chess sites.

use std::collections::HashMap;
use std::sync::Arc;

use chronofish_core::{AiPlayer, Game, PlayerAction, Ruleset, Side};
use serde::{Deserialize, Serialize};

use crate::db::{ActionState, Job, StoredGame};

/// Builds a fresh engine for one analysis, given the game's initial position. Jobs never
/// share the stateful bots that play games.
pub(crate) type EngineFactory = Arc<dyn Fn(&Game) -> Box<dyn AiPlayer> + Send + Sync>;

/// An engine that reports a position score, so it can judge the moves played.
#[derive(Clone)]
pub(crate) struct AnalysisEngine {
    pub id: &'static str,
    pub name: &'static str,
    pub rulesets: &'static [Ruleset],
    pub build: EngineFactory,
}

impl AnalysisEngine {
    pub fn supports(&self, ruleset: Ruleset) -> bool {
        self.rulesets.contains(&ruleset)
    }
}

/// Expected-score loss at or above which a move is a blunder.
const BLUNDER_LOSS: f32 = 0.15;
/// Expected-score loss at or below which a move is as good as the engine's choice.
const GOOD_LOSS: f32 = 0.03;
/// Static evaluation (centipawns) a move must give up, along the engine's best line, to
/// count as a sacrifice.
const SACRIFICE_CENTIPAWNS: i32 = 250;
/// A sacrifice made from an already winning position isn't brilliant.
const BRILLIANT_MAX_BEFORE: f32 = 0.85;
/// Nor is one that leaves the mover lost: the position after must still be playable.
const BRILLIANT_MIN_AFTER: f32 = 0.3;
/// How far along the engine's line to look for the material coming back.
const SACRIFICE_HORIZON: usize = 64;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Category {
    Blunder,
    Neutral,
    Good,
    Brilliant,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AnalysedAction {
    /// The `moves` row this action was recorded in.
    pub sequence: i64,
    pub side: Side,
    pub action: PlayerAction,
    pub category: Category,
    /// Mover's expected score (0 to 1) before and after the action.
    pub before: f32,
    pub after: f32,
    /// Expected score the action gave up against the engine's best, never negative.
    pub loss: f32,
    /// White's advantage on [-1, 1] after the action, for plotting.
    pub white_after: f32,
    /// The engine's choice, present only when it differs from the action played.
    pub best: Option<PlayerAction>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct Counts {
    pub blunder: u32,
    pub neutral: u32,
    pub good: u32,
    pub brilliant: u32,
}

impl Counts {
    fn add(&mut self, category: Category) {
        match category {
            Category::Blunder => self.blunder += 1,
            Category::Neutral => self.neutral += 1,
            Category::Good => self.good += 1,
            Category::Brilliant => self.brilliant += 1,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AnalysisResult {
    pub engine: String,
    pub engine_name: String,
    /// White's advantage on [-1, 1] in the starting position.
    pub white_start: f32,
    pub actions: Vec<AnalysedAction>,
    pub white: Counts,
    pub black: Counts,
}

#[derive(Deserialize)]
struct AnalysisPayload {
    engine: String,
}

/// One action that stands in the final game, with the states either side of it.
#[derive(Clone, Debug)]
pub(crate) struct Step {
    pub sequence: i64,
    pub action: PlayerAction,
    pub before: Game,
    pub after: Game,
}

/// The engine's verdict on one position.
#[derive(Clone, Debug)]
struct Scored {
    /// Score for the side to move, on [-1, 1].
    value: f32,
    best: Option<PlayerAction>,
    line: Vec<PlayerAction>,
}

/// The move or submit a history entry records, whether a player's bare action or a
/// bot's `AiDecision`. Undo and concede entries record none.
fn recorded_action(action: &serde_json::Value) -> Option<PlayerAction> {
    let action = action.get("action").unwrap_or(action);
    serde_json::from_value(action.clone()).ok()
}

fn is_undo(action: &serde_json::Value) -> bool {
    matches!(
        action.get("type").and_then(serde_json::Value::as_str),
        Some("undoStagedMove" | "undoFailedAiAction")
    )
}

/// The actions that stand in the final game, in order. An undo removes the staged move
/// before it, so moves that were taken back are never rated.
pub(crate) fn played_steps(initial: Game, rows: &[ActionState]) -> Vec<Step> {
    let mut current = initial;
    let mut steps: Vec<Step> = Vec::new();
    for row in rows {
        if let Some(action) = recorded_action(&row.action) {
            steps.push(Step {
                sequence: row.sequence,
                action,
                before: current,
                after: row.state.clone(),
            });
        } else if is_undo(&row.action)
            && matches!(
                steps.last(),
                Some(Step {
                    action: PlayerAction::Move { .. },
                    ..
                })
            )
        {
            steps.pop();
        }
        current = row.state.clone();
    }
    steps
}

/// Rates one action from the mover's expected-score loss.
pub(crate) fn categorise(
    loss: f32,
    matches_best: bool,
    before: f32,
    after: f32,
    sacrifice: impl FnOnce() -> bool,
) -> Category {
    if matches_best || loss <= GOOD_LOSS {
        if before <= BRILLIANT_MAX_BEFORE && after >= BRILLIANT_MIN_AFTER && sacrifice() {
            Category::Brilliant
        } else {
            Category::Good
        }
    } else if loss >= BLUNDER_LOSS {
        Category::Blunder
    } else {
        Category::Neutral
    }
}

fn expected(value: f32) -> f32 {
    f32::midpoint(value.clamp(-1.0, 1.0), 1.0)
}

fn white_value(value: f32, side_to_move: Side) -> f32 {
    if side_to_move == Side::White {
        value
    } else {
        -value
    }
}

fn position_key(game: &Game) -> (u64, Side) {
    (game.position_hash(), game.turn())
}

fn score(engine: &mut dyn AiPlayer, game: &Game) -> Result<Scored, String> {
    if let Some(outcome) = game.outcome() {
        let value = match outcome.winner {
            None => 0.0,
            Some(winner) if winner == game.turn() => 1.0,
            Some(_) => -1.0,
        };
        return Ok(Scored {
            value,
            best: None,
            line: Vec::new(),
        });
    }
    let decision = engine.choose_action(game)?;
    let value = decision
        .root_value
        .ok_or("the engine reported no score for the position")?;
    Ok(Scored {
        value: value.clamp(-1.0, 1.0),
        best: Some(decision.action),
        line: decision.principal_variation,
    })
}

/// Whether the move gives up material the engine doesn't win back: the mover's static
/// evaluation drops by [`SACRIFICE_CENTIPAWNS`] along the engine's line from the
/// position after the move, up to the mover's next turn. A forced move is no sacrifice.
fn is_sacrifice(step: &Step, after: &Scored) -> bool {
    use chronofish_classic::eval::relative;

    let PlayerAction::Move { .. } = step.action else {
        return false;
    };
    let mover = step.before.turn();
    if step.before.legal_actions().len() <= 1 {
        return false;
    }
    let mut game = step.after.clone();
    let mut opponent_moved = false;
    for action in after.line.iter().take(SACRIFICE_HORIZON) {
        if opponent_moved && game.turn() == mover {
            break;
        }
        if game.apply_action(*action).is_err() {
            break;
        }
        opponent_moved |= game.turn() != mover;
    }
    if !opponent_moved {
        return false;
    }
    relative(&step.before, mover) - relative(&game, mover) >= SACRIFICE_CENTIPAWNS
}

/// Scores every position of `steps` with `engine` and rates each action. `progress` is
/// told how many distinct positions are done out of the total after each one.
pub(crate) fn analyse(
    engine: &AnalysisEngine,
    instance: &mut dyn AiPlayer,
    initial: &Game,
    steps: &[Step],
    progress: &mut dyn FnMut(usize, usize),
) -> Result<AnalysisResult, String> {
    let mut positions: Vec<&Game> = vec![initial];
    positions.extend(steps.iter().flat_map(|step| [&step.before, &step.after]));
    let mut order = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for game in positions {
        if seen.insert(position_key(game)) {
            order.push(game);
        }
    }
    let total = order.len();
    let mut scores = HashMap::new();
    for (done, game) in order.into_iter().enumerate() {
        scores.insert(position_key(game), score(instance, game)?);
        progress(done + 1, total);
    }
    let lookup = |game: &Game| &scores[&position_key(game)];

    let mut white = Counts::default();
    let mut black = Counts::default();
    let actions = steps
        .iter()
        .map(|step| {
            let mover = step.before.turn();
            let before_scored = lookup(&step.before);
            let after_scored = lookup(&step.after);
            let before = expected(before_scored.value);
            let after_value = if step.after.turn() == mover {
                after_scored.value
            } else {
                -after_scored.value
            };
            let after = expected(after_value);
            let matches_best = before_scored.best == Some(step.action);
            // The engine's own choice loses nothing; a gap there is only the searches
            // either side of it seeing to different depths.
            let loss = if matches_best {
                0.0
            } else {
                (before - after).max(0.0)
            };
            let category = categorise(loss, matches_best, before, after, || {
                is_sacrifice(step, after_scored)
            });
            if mover == Side::White {
                white.add(category);
            } else {
                black.add(category);
            }
            AnalysedAction {
                sequence: step.sequence,
                side: mover,
                action: step.action,
                category,
                before,
                after,
                loss,
                white_after: white_value(after_scored.value, step.after.turn()),
                best: before_scored.best.filter(|_| !matches_best),
            }
        })
        .collect();
    Ok(AnalysisResult {
        engine: engine.id.to_owned(),
        engine_name: engine.name.to_owned(),
        white_start: white_value(lookup(initial).value, initial.turn()),
        actions,
        white,
        black,
    })
}

/// Runs an `analysis` job: loads the finished game, analyses it with the engine named
/// in the payload, and returns the result to store.
pub(crate) fn run_job(
    state: &crate::api::AppState,
    job: &Job,
) -> Result<serde_json::Value, String> {
    let payload: AnalysisPayload =
        serde_json::from_value(job.payload.clone()).map_err(|error| error.to_string())?;
    let engine = state
        .analysis_engines
        .iter()
        .find(|engine| engine.id == payload.engine)
        .ok_or_else(|| format!("unknown analysis engine {}", payload.engine))?;
    let game_id = job.game_id.ok_or("analysis job has no game")?;
    let stored: StoredGame = state
        .database
        .game_by_id(game_id)
        .map_err(|error| error.to_string())?
        .ok_or("the game no longer exists")?;
    let rows = state
        .database
        .action_states(game_id)
        .map_err(|error| error.to_string())?;
    let initial = stored.initial_game();
    let steps = played_steps(initial.clone(), &rows);
    let mut instance = (engine.build)(&initial);
    let mut last_report = std::time::Instant::now();
    let result = analyse(
        engine,
        instance.as_mut(),
        &initial,
        &steps,
        &mut |done, total| {
            // Progress is for display; a write every second or so is plenty.
            if done == 1 || done == total || last_report.elapsed().as_millis() >= 1000 {
                last_report = std::time::Instant::now();
                let _ = state.database.job_progress(
                    job.id,
                    i64::try_from(done).unwrap_or(i64::MAX),
                    i64::try_from(total).unwrap_or(i64::MAX),
                );
            }
        },
    )?;
    serde_json::to_value(result).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use chronofish_classic::{BlueshiftLevel, DeepBlueshift};

    fn blueshift() -> AnalysisEngine {
        AnalysisEngine {
            id: "deep-blueshift",
            name: "Deep Blueshift",
            rulesets: &[Ruleset::Standard],
            build: Arc::new(|_| Box::new(tiny_blueshift())),
        }
    }

    /// A search small enough for a debug-build test.
    fn tiny_blueshift() -> DeepBlueshift {
        DeepBlueshift::level(BlueshiftLevel::Tiny)
    }

    fn row(sequence: i64, action: serde_json::Value, state: &Game) -> ActionState {
        ActionState {
            sequence,
            action,
            state: state.clone(),
        }
    }

    #[test]
    fn thresholds_rate_moves_by_expected_score_loss() {
        assert_eq!(
            categorise(0.40, false, 0.5, 0.5, || false),
            Category::Blunder
        );
        assert_eq!(
            categorise(0.15, false, 0.5, 0.5, || false),
            Category::Blunder
        );
        assert_eq!(
            categorise(0.08, false, 0.5, 0.5, || false),
            Category::Neutral
        );
        assert_eq!(categorise(0.02, false, 0.5, 0.5, || false), Category::Good);
        // Matching the engine is good even when its own score shifts with depth.
        assert_eq!(categorise(0.30, true, 0.5, 0.5, || false), Category::Good);
        assert_eq!(
            categorise(0.0, true, 0.5, 0.5, || true),
            Category::Brilliant
        );
        // Sacrifices from a won position are merely good.
        assert_eq!(categorise(0.0, true, 0.95, 0.95, || true), Category::Good);
        // So are sacrifices from a lost one.
        assert_eq!(categorise(0.0, true, 0.1, 0.1, || true), Category::Good);
    }

    #[test]
    fn undone_staged_moves_are_not_rated() {
        let initial = Game::new(Ruleset::Standard);
        let mut first = initial.clone();
        let moves: Vec<_> = first
            .legal_actions()
            .into_iter()
            .filter(|action| matches!(action, PlayerAction::Move { .. }))
            .take(2)
            .collect();
        first.apply_action(moves[0]).unwrap();
        let mut second = initial.clone();
        second.apply_action(moves[1]).unwrap();
        // Standard chess passes the turn with the move; 5D needs an explicit submit.
        let reply = second.legal_actions()[0];
        let mut submitted = second.clone();
        submitted.apply_action(reply).unwrap();
        let rows = [
            row(1, serde_json::to_value(moves[0]).unwrap(), &first),
            row(2, serde_json::json!({ "type": "undoStagedMove" }), &initial),
            row(
                3,
                serde_json::json!({
                    "action": moves[1],
                    "principalVariation": [],
                    "rootValue": null
                }),
                &second,
            ),
            row(4, serde_json::to_value(reply).unwrap(), &submitted),
            row(5, serde_json::json!({ "type": "concede" }), &submitted),
        ];
        let steps = played_steps(initial, &rows);
        assert_eq!(
            steps.iter().map(|step| step.sequence).collect::<Vec<_>>(),
            [3, 4]
        );
        assert_eq!(steps[0].action, moves[1]);
        assert_eq!(
            steps[0].before.position_hash(),
            rows[1].state.position_hash()
        );
        assert_eq!(steps[1].action, reply);
    }

    #[test]
    fn a_played_game_gets_one_rating_per_action() {
        let initial = Game::new(Ruleset::Standard);
        let mut game = initial.clone();
        let mut player = tiny_blueshift();
        let mut rows = Vec::new();
        for sequence in 1..=8 {
            let action = player.choose_action(&game).unwrap().action;
            game.apply_action(action).unwrap();
            rows.push(row(sequence, serde_json::to_value(action).unwrap(), &game));
        }
        let steps = played_steps(initial.clone(), &rows);
        let engine = blueshift();
        let mut instance = (engine.build)(&initial);
        let mut reports = Vec::new();
        let result = analyse(&engine, instance.as_mut(), &initial, &steps, &mut |d, t| {
            reports.push((d, t));
        })
        .unwrap();
        assert_eq!(result.actions.len(), 8);
        assert_eq!(reports.last().map(|&(d, t)| d == t), Some(true));
        let counted = |c: &Counts| c.blunder + c.neutral + c.good + c.brilliant;
        assert_eq!(counted(&result.white) + counted(&result.black), 8);
        for action in &result.actions {
            assert!((0.0..=1.0).contains(&action.loss), "{action:?}");
            assert_ne!(action.best, Some(action.action));
            if action.best.is_none() {
                assert!(action.loss.abs() < f32::EPSILON, "{action:?}");
            }
        }
        // The same engine at the same budget agrees with its own moves.
        assert!(
            result
                .actions
                .iter()
                .all(|a| a.category != Category::Blunder)
        );
        assert_eq!(
            serde_json::to_value(&result.actions[0]).unwrap()["category"],
            serde_json::to_value(result.actions[0].category).unwrap()
        );
    }
}
