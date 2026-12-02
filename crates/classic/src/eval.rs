//! Handcrafted, network-free position evaluation shared by the classic bots.

use chronofish_core::{Color, Game, Piece, PieceType, PlayerAction, Position};

/// Score of a won game, in centipawns. Search subtracts the turns taken so faster mates rank higher.
pub const MATE: i32 = 1_000_000;

/// Scores closer to [`MATE`] than this are forced wins or losses rather than evaluations.
pub const MATE_THRESHOLD: i32 = MATE - 10_000;

const CHECK_PENALTY: i32 = 60;
/// A royal the opponent can take next turn. Worth more than any material, since its
/// capture ends the game, but short of [`MATE_THRESHOLD`]: it is not yet a proof.
const HANGING_ROYAL_PENALTY: i32 = 20_000;
const TIMELINE_BONUS: i32 = 20;
/// Per square next to a royal that the opponent attacks, from any board.
const ROYAL_ZONE_PENALTY: i32 = 12;

/// Material value in centipawns. Royal pieces are priceless and score zero; losing them ends the game.
#[must_use]
pub const fn piece_value(piece_type: PieceType) -> i32 {
    match piece_type {
        PieceType::Pawn => 100,
        PieceType::Brawn => 120,
        PieceType::Knight | PieceType::CommonKing => 300,
        PieceType::Bishop => 325,
        PieceType::Dragon => 225,
        PieceType::Unicorn => 275,
        PieceType::Rook => 500,
        PieceType::Princess => 800,
        PieceType::Queen | PieceType::RoyalQueen => 900,
        PieceType::King => 0,
    }
}

const fn sign(color: Color) -> i32 {
    match color {
        Color::White => 1,
        Color::Black => -1,
    }
}

/// Small piece-square bonus: centralise minor pieces and advance pawns.
fn placement(piece: Piece, x: i32, y: i32) -> i32 {
    match piece.piece_type {
        PieceType::Knight | PieceType::Bishop | PieceType::Unicorn | PieceType::Dragon => {
            let distance = (2 * x - 7).abs().max((2 * y - 7).abs());
            (7 - distance) * 3
        }
        PieceType::Pawn | PieceType::Brawn => {
            let advanced = match piece.color {
                Color::White => y - 1,
                Color::Black => 6 - y,
            };
            advanced.max(0) * 6
        }
        _ => 0,
    }
}

/// Evaluation in centipawns from White's point of view.
#[must_use]
pub fn evaluate(game: &Game) -> i32 {
    if let Some(outcome) = game.outcome() {
        return outcome.winner.map_or(0, |winner| sign(winner) * MATE);
    }
    let mut score = 0;
    for timeline in game.timelines() {
        let Some(board) = timeline.boards.last() else {
            continue;
        };
        // Pieces on inactive timelines still matter, but cannot influence the present.
        let weight = if game.is_active_timeline(timeline.id) {
            2
        } else {
            1
        };
        let mut material = 0;
        for (y, row) in (0..).zip(&board.board) {
            for (x, square) in (0..).zip(row) {
                if let Some(piece) = square {
                    material += sign(piece.color)
                        * (piece_value(piece.piece_type) + placement(*piece, x, y));
                }
            }
        }
        score += material * weight / 2;
        score += match timeline.owner {
            chronofish_core::TimelineOwner::White => TIMELINE_BONUS,
            chronofish_core::TimelineOwner::Black => -TIMELINE_BONUS,
            chronofish_core::TimelineOwner::Neutral => 0,
        };
    }
    // 5D search runs out of depth mid-turn. Without the hanging penalty, a king left
    // in check on a board already played looks safe, because the capture lies past
    // the horizon.
    for (color, safety) in [Color::White, Color::Black]
        .into_iter()
        .zip(game.royal_safety_both())
    {
        let count = |n: usize| i32::try_from(n).unwrap_or(i32::MAX);
        score -= sign(color)
            * HANGING_ROYAL_PENALTY
                .saturating_mul(count(safety.hanging))
                .saturating_add(CHECK_PENALTY.saturating_mul(count(safety.checked)))
                .saturating_add(ROYAL_ZONE_PENALTY.saturating_mul(count(safety.zone_attacks)));
    }
    score
}

/// Evaluation from `side`'s point of view.
#[must_use]
pub fn relative(game: &Game, side: Color) -> i32 {
    sign(side) * evaluate(game)
}

/// The piece on any board in the multiverse, including past boards.
#[must_use]
pub fn piece_at(game: &Game, position: Position) -> Option<Piece> {
    let timeline = game
        .timelines()
        .iter()
        .find(|timeline| timeline.id == position.timeline_id)?;
    let board = timeline
        .boards
        .iter()
        .rev()
        .find(|board| board.time == position.time)?;
    let x = usize::try_from(position.x).ok()?;
    let y = usize::try_from(position.y).ok()?;
    *board.board.get(y)?.get(x)?
}

/// Most-valuable-victim, least-valuable-attacker ordering key for captures.
#[must_use]
pub fn capture_score(game: &Game, action: PlayerAction) -> Option<i32> {
    let PlayerAction::Move { movement } = action else {
        return None;
    };
    let victim = piece_at(game, movement.to).filter(|piece| piece.color != game.turn())?;
    let attacker = piece_at(game, movement.from).map_or(0, |piece| piece_value(piece.piece_type));
    let victim_value = match victim.piece_type {
        PieceType::King | PieceType::RoyalQueen => 10_000,
        other => piece_value(other),
    };
    Some(victim_value * 16 - attacker / 10)
}

/// Maps a centipawn score onto [-1, 1] for `AiDecision::root_value`.
#[must_use]
pub fn squash(score: i32) -> f32 {
    if score >= MATE_THRESHOLD {
        1.0
    } else if score <= -MATE_THRESHOLD {
        -1.0
    } else {
        (f64::from(score) / 400.0).tanh() as f32
    }
}

#[cfg(test)]
mod tests {
    use chronofish_core::Ruleset;

    use super::*;

    #[test]
    fn opening_positions_are_balanced() {
        for ruleset in [
            Ruleset::Standard,
            Ruleset::Multiverse,
            Ruleset::MultiverseVariant,
        ] {
            assert_eq!(evaluate(&Game::new(ruleset)), 0, "{ruleset}");
        }
    }

    #[test]
    fn a_queen_eyeing_the_king_counts_against_that_king() {
        let mut game = Game::new(Ruleset::Multiverse);
        assert_eq!(game.royal_safety(Color::Black).zone_attacks, 0);
        for (from, to) in [((4, 1), (4, 3)), ((4, 6), (4, 4)), ((3, 0), (7, 4))] {
            let action = game
                .legal_actions()
                .into_iter()
                .find(|action| {
                    matches!(action, PlayerAction::Move { movement }
                        if (movement.from.x, movement.from.y) == from
                            && (movement.to.x, movement.to.y) == to
                            && movement.from.timeline_id == movement.to.timeline_id
                            && movement.from.time == movement.to.time)
                })
                .unwrap();
            game.apply_action(action).unwrap();
            game.submit_turn().unwrap();
        }
        // Qh5 hits f7, next to the black king.
        assert!(game.royal_safety(Color::Black).zone_attacks >= 1);
        assert_eq!(game.royal_safety(Color::White).zone_attacks, 0);
    }

    #[test]
    fn squash_saturates_at_mate() {
        assert!((squash(MATE - 3) - 1.0).abs() < f32::EPSILON);
        assert!(squash(0).abs() < f32::EPSILON);
        assert!(squash(-300) < 0.0);
    }
}
