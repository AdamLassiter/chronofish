//! Deep Blueshift: a classic alpha-beta engine racing towards the present.
//!
//! Search runs over *actions* rather than plies. A 5D turn is several staged moves
//! followed by `SubmitTurn`, while standard chess submits automatically, so the score
//! is negated only when an action hands the turn to the opponent.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use chronofish_core::{
    AiDecision, AiPlayer, AiProfile, Color, Game, PieceType, PlayerAction, Position,
};

use crate::eval::{MATE, MATE_THRESHOLD, capture_score, piece_at, relative, squash};

const INFINITY: i32 = MATE + 1;
const TABLE_LIMIT: usize = 1 << 20;

/// Quiet moves that cut off are remembered per (from square, to square, travels).
const HISTORY_SIZE: usize = 64 * 64 * 2;

fn history_index(action: PlayerAction) -> Option<usize> {
    let PlayerAction::Move { movement } = action else {
        return None;
    };
    let square = |position: Position| usize::try_from(position.y * 8 + position.x).ok();
    let travels = movement.from.timeline_id != movement.to.timeline_id
        || movement.from.time != movement.to.time;
    Some((square(movement.from)? * 64 + square(movement.to)?) * 2 + usize::from(travels))
}

/// Among quiet moves, try the pieces that decide games first: queens and knights,
/// then rooks and bishops, then the king, then pawns.
const fn piece_priority(piece: PieceType) -> i32 {
    match piece {
        PieceType::Queen | PieceType::RoyalQueen | PieceType::Knight => 3,
        PieceType::Rook
        | PieceType::Bishop
        | PieceType::Princess
        | PieceType::Unicorn
        | PieceType::Dragon => 2,
        PieceType::King | PieceType::CommonKing => 1,
        PieceType::Pawn | PieceType::Brawn => 0,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BlueshiftConfig {
    /// Hard cap on nodes per decision; keeps move time bounded and deterministic.
    pub max_nodes: usize,
    /// Deepest iterative-deepening iteration, in actions.
    pub max_depth: u32,
    /// Extra capture-only actions searched beyond the nominal depth.
    pub quiescence_depth: u32,
    /// Optional wall-clock cap per decision, for interactive callers. Bots leave it
    /// unset so that their play stays deterministic.
    pub time_limit: Option<Duration>,
}

impl Default for BlueshiftConfig {
    fn default() -> Self {
        Self {
            max_nodes: BlueshiftLevel::Hard.max_nodes(),
            max_depth: 24,
            quiescence_depth: 4,
            time_limit: None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Bound {
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy)]
struct Entry {
    depth: u32,
    score: i32,
    bound: Bound,
    best: Option<PlayerAction>,
}

/// Position, side to move, and the ordering constraint the position was searched under:
/// the same boards searched under a constraint offer fewer moves, so they score apart.
type TableKey = (u64, Color, Option<i32>);

fn key(game: &Game, after: Option<i32>) -> TableKey {
    (game.position_hash(), game.turn(), after)
}

/// The timeline of a move that stays on its own board on an active timeline.
///
/// Such a move only appends a board to its own timeline at the present, which leaves
/// every other board, and the present itself, unchanged. Two of them on different
/// timelines therefore commute: either order is legal and reaches the same position.
/// Search plays them in rising timeline order only, which removes the reorderings of
/// one 5D turn without losing any position it can reach. Moves between boards, and
/// moves that wake an inactive timeline, can change what else is playable, so they are
/// never reordered.
fn local_timeline(game: &Game, action: PlayerAction) -> Option<i32> {
    let PlayerAction::Move { movement } = action else {
        return None;
    };
    (movement.from.timeline_id == movement.to.timeline_id
        && movement.from.time == movement.to.time
        && game.is_active_timeline(movement.from.timeline_id))
    .then_some(movement.from.timeline_id)
}

/// The ordering constraint after `action`: set when it was a board-local move and the
/// mover still has the turn.
fn constraint_after(game: &Game, action: PlayerAction, child: &Game) -> Option<i32> {
    if child.turn() == game.turn() {
        local_timeline(game, action)
    } else {
        None
    }
}

#[cfg(test)]
thread_local! {
    /// Lets tests compare against the unconstrained search.
    static REORDER_TURNS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

#[cfg(test)]
pub(crate) fn set_reorder_turns(enabled: bool) {
    REORDER_TURNS.with(|cell| cell.set(enabled));
}

/// Whether `action` is a board-local move that must come before the one played last.
fn out_of_order(game: &Game, action: PlayerAction, after: Option<i32>) -> bool {
    #[cfg(test)]
    if !REORDER_TURNS.with(std::cell::Cell::get) {
        return false;
    }
    after.is_some_and(|last| local_timeline(game, action).is_some_and(|timeline| timeline < last))
}

/// Mate scores count turns from the root. The table stores them counted from the
/// entry's own position instead, so they stay right when that position is reached at
/// another distance, or searched again as a later decision's root.
fn to_table(score: i32, turns: u32) -> i32 {
    let turns = i32::try_from(turns).unwrap_or(i32::MAX);
    if score >= MATE_THRESHOLD {
        score.saturating_add(turns)
    } else if score <= -MATE_THRESHOLD {
        score.saturating_sub(turns)
    } else {
        score
    }
}

/// Inverse of [`to_table`] for a position `turns` from the current root.
fn from_table(score: i32, turns: u32) -> i32 {
    let turns = i32::try_from(turns).unwrap_or(i32::MAX);
    if score >= MATE_THRESHOLD {
        score.saturating_sub(turns)
    } else if score <= -MATE_THRESHOLD {
        score.saturating_add(turns)
    } else {
        score
    }
}

/// Difficulty presets: the same engine with a smaller or larger node budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlueshiftLevel {
    /// A search small enough for debug-build tests; not offered as an opponent.
    Tiny,
    Easy,
    Medium,
    Hard,
    /// Ten times Hard's budget, played as Deepest Blueshift.
    Max,
}

impl BlueshiftLevel {
    pub const ALL: [Self; 5] = [Self::Tiny, Self::Easy, Self::Medium, Self::Hard, Self::Max];

    /// Node budget per decision. Hard is the default configuration.
    #[must_use]
    pub const fn max_nodes(self) -> usize {
        match self {
            Self::Tiny => 300,
            Self::Easy => 10_000,
            Self::Medium => 100_000,
            Self::Hard => 1_000_000,
            Self::Max => 10_000_000,
        }
    }

    #[must_use]
    pub const fn profile(self) -> AiProfile {
        match self {
            Self::Tiny => AiProfile {
                username: "bot-deep-blueshift-tiny",
                display_name: "Deep Blueshift (tiny)",
            },
            Self::Easy => AiProfile {
                username: "bot-deep-blueshift-easy",
                display_name: "Deep Blueshift (easy)",
            },
            Self::Medium => AiProfile {
                username: "bot-deep-blueshift-medium",
                display_name: "Deep Blueshift (medium)",
            },
            Self::Hard => AiProfile {
                username: "bot-deep-blueshift",
                display_name: "Deep Blueshift",
            },
            Self::Max => AiProfile {
                username: "bot-deepest-blueshift",
                display_name: "Deepest Blueshift (max)",
            },
        }
    }
}

/// Iterative-deepening negamax with a transposition table and quiescence search.
pub struct DeepBlueshift {
    config: BlueshiftConfig,
    profile: AiProfile,
    table: HashMap<TableKey, Entry>,
}

impl DeepBlueshift {
    /// A custom configuration, playing under the Hard account.
    #[must_use]
    pub fn new(config: BlueshiftConfig) -> Self {
        Self {
            config,
            profile: BlueshiftLevel::Hard.profile(),
            table: HashMap::new(),
        }
    }

    /// A difficulty preset with its own account.
    #[must_use]
    pub fn level(level: BlueshiftLevel) -> Self {
        Self {
            profile: level.profile(),
            ..Self::new(BlueshiftConfig {
                max_nodes: level.max_nodes(),
                ..BlueshiftConfig::default()
            })
        }
    }

    /// Keeps a preset's account while overriding its node budget.
    #[must_use]
    pub const fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.config.max_nodes = max_nodes;
        self
    }

    /// Also stops each search once `limit` has elapsed, keeping the deepest finished result.
    #[must_use]
    pub const fn with_time_limit(mut self, limit: Duration) -> Self {
        self.config.time_limit = Some(limit);
        self
    }
}

impl Default for DeepBlueshift {
    fn default() -> Self {
        Self::new(BlueshiftConfig::default())
    }
}

struct Search<'a> {
    config: BlueshiftConfig,
    table: &'a mut HashMap<TableKey, Entry>,
    nodes: usize,
    aborted: bool,
    deadline: Option<Instant>,
    history: Box<[i32]>,
}

/// An action in search order, and whether a cutoff by it is recorded in the history.
type Ordered = (PlayerAction, bool);

#[derive(Clone, Copy)]
enum Mode {
    Full(u32),
    Quiet(u32),
}

impl Search<'_> {
    fn tick(&mut self) -> bool {
        self.nodes += 1;
        // Reading the clock every node would cost more than a cheap node.
        if self.nodes > self.config.max_nodes
            || (self.nodes.is_multiple_of(64)
                && self.deadline.is_some_and(|end| Instant::now() >= end))
        {
            self.aborted = true;
        }
        self.aborted
    }

    /// Orders actions: table move, captures by MVV-LVA, quiet moves, then submission.
    ///
    /// Quiet moves on a board where the mover's royal is attacked come first, since they
    /// may be the only answers. The rest follow the history of earlier cutoffs, then
    /// [`piece_priority`]. Only those remaining quiet moves, other than the king's, earn
    /// history.
    fn ordered(
        &self,
        game: &Game,
        preferred: Option<PlayerAction>,
        captures_only: bool,
        after: Option<i32>,
    ) -> Vec<Ordered> {
        let mover = game.turn();
        let threatened = if captures_only {
            Vec::new()
        } else {
            game.checked_royals()
                .into_iter()
                .filter(|royal| piece_at(game, *royal).is_some_and(|piece| piece.color == mover))
                .map(|royal| royal.timeline_id)
                .collect()
        };
        let mut scored = game
            .legal_actions()
            .into_iter()
            .filter_map(|action| {
                if out_of_order(game, action, after) {
                    return None;
                }
                let capture = capture_score(game, action);
                if captures_only && capture.is_none() {
                    return None;
                }
                let (order, learns) = if Some(action) == preferred {
                    (i32::MAX, false)
                } else if let Some(capture) = capture {
                    (1_000_000 + capture, false)
                } else if let PlayerAction::Move { movement } = action {
                    let piece = piece_at(game, movement.from).map(|piece| piece.piece_type);
                    if threatened.contains(&movement.from.timeline_id) {
                        (900_000, false)
                    } else {
                        let history = history_index(action)
                            .map_or(0, |index| self.history[index].min(100_000));
                        let priority = piece.map_or(0, piece_priority);
                        let royal = matches!(
                            piece,
                            Some(PieceType::King | PieceType::RoyalQueen | PieceType::CommonKing)
                        );
                        (history * 4 + priority, !royal)
                    }
                } else {
                    (-1, false)
                };
                Some((order, (action, learns)))
            })
            .collect::<Vec<_>>();
        // Stable sort keeps move generation order among equals, so search stays deterministic.
        scored.sort_by_key(|(order, _)| std::cmp::Reverse(*order));
        scored.into_iter().map(|(_, action)| action).collect()
    }

    /// Score of playing `action` from `game`, from the mover's point of view.
    fn child(
        &mut self,
        game: &Game,
        action: PlayerAction,
        mode: Mode,
        turns: u32,
        alpha: i32,
        beta: i32,
    ) -> Option<i32> {
        let mover = game.turn();
        let mut child = game.clone();
        child.apply_action(action).ok()?;
        if let Some(outcome) = child.outcome() {
            // Distance counts turns, not actions: a 5D turn can take any number of
            // moves, and padding one with extra moves does not put the loss off.
            let distance = i32::try_from(turns + 1).unwrap_or(i32::MAX);
            return Some(match outcome.winner {
                Some(winner) if winner == mover => MATE - distance,
                Some(_) => -(MATE - distance),
                None => 0,
            });
        }
        let same_side = child.turn() == mover;
        let turns = if same_side { turns } else { turns + 1 };
        let after = constraint_after(game, action, &child);
        let (child_alpha, child_beta) = if same_side {
            (alpha, beta)
        } else {
            (-beta, -alpha)
        };
        let score = match mode {
            Mode::Full(depth) => self.negamax(&child, depth, turns, after, child_alpha, child_beta),
            Mode::Quiet(depth) => self.quiescence(&child, depth, turns, child_alpha, child_beta),
        };
        Some(if same_side { score } else { -score })
    }

    fn quiescence(
        &mut self,
        game: &Game,
        depth: u32,
        turns: u32,
        mut alpha: i32,
        beta: i32,
    ) -> i32 {
        if self.tick() {
            return 0;
        }
        let mut stand = relative(game, game.turn());
        if depth == 0 {
            return stand;
        }
        // Once the turn can be submitted, standing pat means submitting: the opponent
        // then gets its captures. Scoring the position before that would bank a
        // capture the opponent simply takes back, and 5D turns end there constantly.
        if game.can_submit() {
            match self.child(
                game,
                PlayerAction::SubmitTurn,
                Mode::Quiet(depth - 1),
                turns,
                alpha,
                beta,
            ) {
                Some(score) if !self.aborted => stand = score,
                Some(_) => return 0,
                None => {}
            }
        }
        if stand >= beta {
            return stand;
        }
        alpha = alpha.max(stand);
        let mut best = stand;
        for (action, _) in self.ordered(game, None, true, None) {
            let Some(score) = self.child(game, action, Mode::Quiet(depth - 1), turns, alpha, beta)
            else {
                continue;
            };
            if self.aborted {
                return 0;
            }
            best = best.max(score);
            alpha = alpha.max(score);
            if alpha >= beta {
                break;
            }
        }
        best
    }

    fn negamax(
        &mut self,
        game: &Game,
        depth: u32,
        turns: u32,
        after: Option<i32>,
        mut alpha: i32,
        mut beta: i32,
    ) -> i32 {
        if depth == 0 {
            // Quiescence only searches captures, so a quiet move played above it could
            // not be put after them: it searches every order.
            return self.quiescence(game, self.config.quiescence_depth, turns, alpha, beta);
        }
        if self.tick() {
            return 0;
        }
        let key = key(game, after);
        let entry = self.table.get(&key).copied();
        if let Some(entry) = entry.filter(|entry| entry.depth >= depth) {
            let score = from_table(entry.score, turns);
            match entry.bound {
                Bound::Exact => return score,
                Bound::Lower => alpha = alpha.max(score),
                Bound::Upper => beta = beta.min(score),
            }
            if alpha >= beta {
                return score;
            }
        }
        let original_alpha = alpha;
        let mut best = -INFINITY;
        let mut best_action = None;
        let actions = self.ordered(game, entry.and_then(|entry| entry.best), false, after);
        if actions.is_empty() && after.is_some() && !game.legal_actions().is_empty() {
            // Every move here must come before the last one played. This line is a
            // reordering of another that the search does visit, so it must never win.
            return -INFINITY;
        }
        for (action, learns) in actions {
            let Some(score) = self.child(game, action, Mode::Full(depth - 1), turns, alpha, beta)
            else {
                continue;
            };
            if self.aborted {
                return 0;
            }
            if score > best {
                best = score;
                best_action = Some(action);
            }
            alpha = alpha.max(score);
            if alpha >= beta {
                if learns && let Some(index) = history_index(action) {
                    let bonus = i32::try_from(depth * depth).unwrap_or(i32::MAX);
                    self.history[index] = self.history[index].saturating_add(bonus);
                }
                break;
            }
        }
        if best_action.is_none() {
            // No playable action but no recorded outcome: fall back to the static view.
            return relative(game, game.turn());
        }
        let bound = if best <= original_alpha {
            Bound::Upper
        } else if best >= beta {
            Bound::Lower
        } else {
            Bound::Exact
        };
        if self.table.len() >= TABLE_LIMIT {
            self.table.clear();
        }
        self.table.insert(
            key,
            Entry {
                depth,
                score: to_table(best, turns),
                bound,
                best: best_action,
            },
        );
        best
    }

    /// One root iteration. Returns the best action and score, or `None` if aborted.
    fn root(
        &mut self,
        game: &Game,
        depth: u32,
        previous: Option<PlayerAction>,
    ) -> Option<(PlayerAction, i32)> {
        let mut alpha = -INFINITY;
        let mut best = None;
        for (action, _) in self.ordered(game, previous, false, None) {
            let Some(score) = self.child(game, action, Mode::Full(depth - 1), 0, alpha, INFINITY)
            else {
                continue;
            };
            if self.aborted {
                // A partial first iteration still beats an arbitrary fallback.
                return if previous.is_none() { best } else { None };
            }
            if best.is_none_or(|(_, best_score)| score > best_score) {
                best = Some((action, score));
            }
            alpha = alpha.max(score);
        }
        if let Some((action, score)) = best {
            self.table.insert(
                key(game, None),
                Entry {
                    depth,
                    score,
                    bound: Bound::Exact,
                    best: Some(action),
                },
            );
        }
        best
    }
}

impl DeepBlueshift {
    fn principal_variation(
        &self,
        game: &Game,
        first: PlayerAction,
        limit: u32,
    ) -> Vec<PlayerAction> {
        let mut line = vec![first];
        let mut position = game.clone();
        if position.apply_action(first).is_err() {
            return line;
        }
        let mut after = constraint_after(game, first, &position);
        while line.len() < limit as usize && position.outcome().is_none() {
            let Some(action) = self
                .table
                .get(&key(&position, after))
                .and_then(|entry| entry.best)
            else {
                break;
            };
            let before = position.clone();
            if position.apply_action(action).is_err() {
                break;
            }
            after = constraint_after(&before, action, &position);
            line.push(action);
        }
        line
    }
}

impl AiPlayer for DeepBlueshift {
    fn profile(&self) -> AiProfile {
        self.profile
    }

    fn choose_action(&mut self, game: &Game) -> Result<AiDecision, String> {
        let fallback = game
            .legal_actions()
            .first()
            .copied()
            .ok_or_else(|| "no legal action is available".to_owned())?;
        let (action, score, depth) = self.search(game).unwrap_or((fallback, 0, 1));
        Ok(AiDecision {
            action,
            principal_variation: self.principal_variation(game, action, depth),
            root_value: Some(squash(score)),
        })
    }
}

impl DeepBlueshift {
    /// Searches `game` and scores it in centipawns for the side to move.
    ///
    /// Scores at or beyond [`MATE_THRESHOLD`] in magnitude are forced results. If the
    /// budget runs out before the first iteration finishes, this falls back to the
    /// static evaluation. A finished game scores `None`.
    pub fn evaluate(&mut self, game: &Game) -> Option<i32> {
        if game.outcome().is_some() {
            return None;
        }
        Some(
            self.search(game)
                .map_or_else(|| relative(game, game.turn()), |(_, score, _)| score),
        )
    }

    /// Iterative deepening up to the configured depth and node budget.
    fn search(&mut self, game: &Game) -> Option<(PlayerAction, i32, u32)> {
        // Search only plays forward, so its positions need no undo state or notation.
        let game = &game.for_search();
        let mut search = Search {
            config: self.config,
            table: &mut self.table,
            nodes: 0,
            aborted: false,
            deadline: self.config.time_limit.map(|limit| Instant::now() + limit),
            history: vec![0; HISTORY_SIZE].into_boxed_slice(),
        };
        let mut best: Option<(PlayerAction, i32, u32)> = None;
        for depth in 1..=self.config.max_depth.max(1) {
            match search.root(game, depth, best.map(|(action, _, _)| action)) {
                Some((action, score)) => {
                    best = Some((action, score, depth));
                    if search.aborted || score.abs() >= MATE_THRESHOLD {
                        break;
                    }
                }
                None => break,
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::{from_table, to_table};
    use crate::eval::MATE;

    #[test]
    fn table_mate_scores_move_with_the_position() {
        // Found one turn from the root: the win comes on the third turn, two after the entry.
        let stored = to_table(MATE - 3, 1);
        assert_eq!(stored, MATE - 2);
        // Met again three turns from a later root, the same win is five turns away.
        assert_eq!(from_table(stored, 3), MATE - 5);
        assert_eq!(from_table(to_table(-(MATE - 4), 2), 0), -(MATE - 2));
        assert_eq!(
            from_table(to_table(150, 3), 7),
            150,
            "plain scores are left alone"
        );
    }
}
