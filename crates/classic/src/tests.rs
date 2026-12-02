use chronofish_core::{AiPlayer, Color, Game, PlayerAction, Ruleset};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::{
    BlueshiftConfig, BlueshiftLevel, CarlsenConfig, DeepBlueshift, Grabablanca, MonteCarlsen,
};

/// Plays the move between two squares of the present board, submitting if the turn stays open.
fn play(game: &mut Game, from: (i32, i32), to: (i32, i32)) {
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
        .unwrap_or_else(|| panic!("{from:?} -> {to:?} is not legal"));
    let mover = game.turn();
    game.apply_action(action).unwrap();
    if game.turn() == mover && game.legal_actions().contains(&PlayerAction::SubmitTurn) {
        game.submit_turn().unwrap();
    }
}

fn squares(action: PlayerAction) -> Option<((i32, i32), (i32, i32))> {
    match action {
        PlayerAction::Move { movement } => Some((
            (movement.from.x, movement.from.y),
            (movement.to.x, movement.to.y),
        )),
        PlayerAction::SubmitTurn => None,
    }
}

/// 1. f3 e5 2. g4, with Black to play Qh4#.
fn fools_mate() -> Game {
    let mut game = Game::new(Ruleset::Standard);
    play(&mut game, (5, 1), (5, 2));
    play(&mut game, (4, 6), (4, 4));
    play(&mut game, (6, 1), (6, 3));
    game
}

/// 1. e4 d6 2. Qg4, leaving the queen to the c8 bishop.
fn hanging_queen() -> Game {
    let mut game = Game::new(Ruleset::Standard);
    play(&mut game, (4, 1), (4, 3));
    play(&mut game, (3, 6), (3, 5));
    play(&mut game, (3, 0), (6, 3));
    game
}

fn random_opening(ruleset: Ruleset, seed: u64, actions: usize) -> Game {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut game = Game::new(ruleset);
    for _ in 0..actions {
        let legal = game.legal_actions();
        if legal.is_empty() {
            break;
        }
        let mut next = game.clone();
        next.apply_action(legal[rng.random_range(0..legal.len())])
            .unwrap();
        if next.outcome().is_some() {
            break;
        }
        game = next;
    }
    game
}

fn small_bots() -> Vec<Box<dyn AiPlayer>> {
    vec![
        Box::new(Grabablanca::new(3)),
        Box::new(DeepBlueshift::new(BlueshiftConfig {
            max_nodes: 2_000,
            ..BlueshiftConfig::default()
        })),
        Box::new(MonteCarlsen::new(
            CarlsenConfig {
                iterations: 60,
                rollout_actions: 4,
                ..CarlsenConfig::default()
            },
            5,
        )),
    ]
}

#[test]
fn every_bot_returns_legal_actions_in_every_ruleset() {
    for ruleset in [
        Ruleset::Standard,
        Ruleset::Multiverse,
        Ruleset::MultiverseVariant,
    ] {
        for game in [Game::new(ruleset), random_opening(ruleset, 41, 10)] {
            for mut bot in small_bots() {
                let decision = bot.choose_action(&game).expect("bot action");
                let mut next = game.clone();
                next.apply_action(decision.action).unwrap_or_else(|error| {
                    panic!("{} in {ruleset}: {error}", bot.profile().username)
                });
                assert_eq!(decision.principal_variation.first(), Some(&decision.action));
            }
        }
    }
}

#[test]
fn search_bots_find_fools_mate() {
    let game = fools_mate();
    let mut blueshift = DeepBlueshift::new(BlueshiftConfig {
        max_nodes: 20_000,
        ..BlueshiftConfig::default()
    });
    let mut carlsen = MonteCarlsen::new(
        CarlsenConfig {
            iterations: 400,
            rollout_actions: 4,
            ..CarlsenConfig::default()
        },
        11,
    );
    let mut greedy = Grabablanca::new(1);
    for bot in [
        &mut blueshift as &mut dyn AiPlayer,
        &mut carlsen,
        &mut greedy,
    ] {
        let decision = bot.choose_action(&game).unwrap();
        assert_eq!(
            squares(decision.action),
            Some(((3, 7), (7, 3))),
            "{} missed Qh4#",
            bot.profile().username
        );
        let mut next = game.clone();
        next.apply_action(decision.action).unwrap();
        assert!(
            next.outcome()
                .is_some_and(|outcome| outcome.winner.is_some())
        );
    }
}

#[test]
fn greedy_and_alpha_beta_take_a_hanging_queen() {
    let game = hanging_queen();
    let mut greedy = Grabablanca::new(9);
    let mut blueshift = DeepBlueshift::new(BlueshiftConfig {
        max_nodes: 5_000,
        ..BlueshiftConfig::default()
    });
    for bot in [&mut greedy as &mut dyn AiPlayer, &mut blueshift] {
        let decision = bot.choose_action(&game).unwrap();
        assert_eq!(
            squares(decision.action),
            Some(((2, 7), (6, 3))),
            "{} left the queen",
            bot.profile().username
        );
    }
}

#[test]
fn alpha_beta_is_deterministic_under_a_node_budget() {
    let game = random_opening(Ruleset::Multiverse, 7, 8);
    let config = BlueshiftConfig {
        max_nodes: 1_500,
        ..BlueshiftConfig::default()
    };
    let first = DeepBlueshift::new(config).choose_action(&game).unwrap();
    let second = DeepBlueshift::new(config).choose_action(&game).unwrap();
    assert_eq!(first.action, second.action);
    assert_eq!(first.principal_variation, second.principal_variation);
}

#[test]
fn bots_have_distinct_accounts() {
    let names = small_bots()
        .iter()
        .map(|bot| bot.profile().username)
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        ["bot-grabablanca", "bot-deep-blueshift", "bot-monte-carlsen"]
    );
}

#[test]
fn blueshift_levels_have_rising_budgets_and_their_own_accounts() {
    assert_eq!(
        BlueshiftLevel::Hard.max_nodes(),
        BlueshiftConfig::default().max_nodes
    );
    assert!(
        BlueshiftLevel::ALL
            .windows(2)
            .all(|pair| pair[0].max_nodes() < pair[1].max_nodes())
    );
    let names = BlueshiftLevel::ALL.map(|level| DeepBlueshift::level(level).profile().username);
    assert_eq!(
        names,
        [
            "bot-deep-blueshift-tiny",
            "bot-deep-blueshift-easy",
            "bot-deep-blueshift-medium",
            "bot-deep-blueshift",
            "bot-deepest-blueshift"
        ]
    );
    assert_eq!(
        DeepBlueshift::default().profile().username,
        "bot-deep-blueshift"
    );
}

#[test]
fn time_limit_bounds_an_unbounded_node_budget_and_still_scores() {
    let game = random_opening(Ruleset::Multiverse, 7, 8);
    let started = std::time::Instant::now();
    let score = DeepBlueshift::new(BlueshiftConfig {
        max_nodes: usize::MAX,
        max_depth: 64,
        ..BlueshiftConfig::default()
    })
    .with_time_limit(std::time::Duration::from_millis(100))
    .evaluate(&game);
    assert!(score.is_some(), "an unfinished game always gets a score");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(2),
        "search ran for {:?}",
        started.elapsed()
    );
}

/// Multiverse 1. e4 f6 2. d4 e5 3. Qh5+: Black is in check, with exd4 on offer.
fn multiverse_check_with_a_bait_capture() -> Game {
    let mut game = Game::new(Ruleset::Multiverse);
    play(&mut game, (4, 1), (4, 3));
    play(&mut game, (5, 6), (5, 5));
    play(&mut game, (3, 1), (3, 3));
    play(&mut game, (4, 6), (4, 4));
    play(&mut game, (3, 0), (7, 4));
    assert!(!game.checked_royals().is_empty(), "Qh5 should give check");
    game
}

#[test]
fn a_king_left_attacked_on_a_played_board_scores_as_lost() {
    let game = multiverse_check_with_a_bait_capture();
    let staged = |from, to| {
        let mut next = game.clone();
        let action = next
            .legal_actions()
            .into_iter()
            .find(|action| squares(*action) == Some((from, to)))
            .unwrap();
        next.apply_action(action).unwrap();
        assert_eq!(
            next.turn(),
            Color::Black,
            "the turn stays open until submitted"
        );
        crate::eval::relative(&next, Color::Black)
    };
    let block = staged((6, 6), (6, 5));
    let grab = staged((4, 4), (3, 3));
    assert!(
        block - grab > 5_000,
        "blocking scored {block}, grabbing the pawn and leaving the king scored {grab}"
    );
}

#[test]
fn alpha_beta_answers_a_check_it_cannot_search_past() {
    let game = multiverse_check_with_a_bait_capture();
    // One action deep: the search never reaches White's reply, so only the eval can see it.
    let decision = DeepBlueshift::new(BlueshiftConfig {
        max_depth: 1,
        ..BlueshiftConfig::default()
    })
    .choose_action(&game)
    .unwrap();
    let mut next = game.clone();
    next.apply_action(decision.action).unwrap();
    assert!(
        next.hanging_royals(Color::Black).is_empty(),
        "{:?} left the king en prise on the board it played",
        decision.action
    );
}

/// Whether the side to move can capture a royal with its very next action.
fn wins_at_once(game: &Game) -> bool {
    let mover = game.turn();
    game.legal_actions().into_iter().any(|action| {
        let mut next = game.clone();
        next.apply_action(action).is_ok()
            && next
                .outcome()
                .is_some_and(|outcome| outcome.winner == Some(mover))
    })
}

/// Whether every way of finishing the mover's turn hands the opponent a royal capture.
fn every_turn_loses_at_once(game: &Game) -> bool {
    let mover = game.turn();
    game.legal_actions().into_iter().all(|action| {
        let mut next = game.clone();
        next.apply_action(action).unwrap();
        match next.outcome() {
            Some(outcome) => outcome.winner != Some(mover),
            None if next.turn() == mover => every_turn_loses_at_once(&next),
            None => wins_at_once(&next),
        }
    })
}

/// A random multiverse opening that leaves Black lost whatever it plays.
fn lost_multiverse_position() -> Game {
    let game = random_opening(Ruleset::Multiverse, 146, 16);
    assert_eq!(game.turn(), Color::Black);
    assert!(every_turn_loses_at_once(&game));
    game
}

fn exhaustive(max_depth: u32) -> DeepBlueshift {
    DeepBlueshift::new(BlueshiftConfig {
        max_nodes: usize::MAX,
        max_depth,
        ..BlueshiftConfig::default()
    })
}

#[test]
fn mate_distance_counts_turns_not_actions() {
    let game = lost_multiverse_position();
    let score = exhaustive(8).evaluate(&game).unwrap();
    // However many actions Black's turn takes, White captures in the turn after it.
    assert_eq!(score, -(crate::eval::MATE - 2));
}

#[test]
fn a_lost_side_plays_the_statically_best_move() {
    let game = lost_multiverse_position();
    let decision = exhaustive(8).choose_action(&game).unwrap();
    assert!(
        decision.root_value.is_some_and(|value| value <= -1.0),
        "the position is lost: {:?}",
        decision.root_value
    );
    // Every action loses as fast, so the opponent's win should be as hard to see as
    // possible: the tie goes to the move a shallow search likes best, not the first in
    // move order.
    let shallow = exhaustive(1).choose_action(&game).unwrap();
    assert_eq!(
        decision.action, shallow.action,
        "{:?} is not the best-looking loss",
        decision.action
    );
}

/// Random openings whose side to move has more than one board to play.
fn multi_board_positions(reference: bool) -> Vec<Game> {
    (0..400)
        .filter_map(|seed| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut game = if reference {
                Game::new_reference(Ruleset::Multiverse)
            } else {
                Game::new(Ruleset::Multiverse)
            };
            for _ in 0..rng.random_range(8..30) {
                let legal = game.legal_actions();
                let mut next = game.clone();
                next.apply_action(*legal.get(rng.random_range(0..legal.len().max(1)))?)
                    .ok()?;
                if next.outcome().is_some() {
                    return None;
                }
                game = next;
            }
            let boards = game
                .legal_actions()
                .into_iter()
                .filter_map(|action| match action {
                    PlayerAction::Move { movement } => Some(movement.from.timeline_id),
                    PlayerAction::SubmitTurn => None,
                })
                .collect::<std::collections::BTreeSet<_>>();
            (boards.len() > 1).then_some(game)
        })
        .take(12)
        .collect()
}

/// Exhaustive fixed-depth scores agree with and without the board-order constraint.
fn assert_board_order_loses_nothing(positions: usize) {
    for reference in [false, true] {
        let mut games = multi_board_positions(reference);
        assert!(games.len() >= 6, "only {} positions", games.len());
        games.sort_by_key(|game| game.legal_actions().len());
        for (index, game) in games.iter().take(positions).enumerate() {
            let score = |reorder| {
                crate::alphabeta::set_reorder_turns(reorder);
                let score = exhaustive(3).evaluate(game);
                crate::alphabeta::set_reorder_turns(true);
                score
            };
            assert_eq!(
                score(true),
                score(false),
                "position {index} (reference rules: {reference})"
            );
        }
    }
}

#[test]
fn playing_a_turn_in_board_order_loses_nothing() {
    assert_board_order_loses_nothing(2);
}

/// The same check over every sampled position: about an hour in release mode.
#[test]
#[ignore = "slow: run with --ignored in release mode"]
fn playing_a_turn_in_board_order_loses_nothing_anywhere() {
    assert_board_order_loses_nothing(usize::MAX);
}

/// Multiverse 1. e4 e5 2. Qh5 Nc6: Qxe5+ and Qxf7+ each take a pawn and lose the queen.
fn defended_pawns() -> Game {
    let mut game = Game::new(Ruleset::Multiverse);
    play(&mut game, (4, 1), (4, 3));
    play(&mut game, (4, 6), (4, 4));
    play(&mut game, (3, 0), (7, 4));
    play(&mut game, (1, 7), (2, 5));
    game
}

#[test]
fn quiescence_lets_the_opponent_recapture_after_the_turn() {
    let game = defended_pawns();
    let decision = DeepBlueshift::new(BlueshiftConfig {
        max_nodes: usize::MAX,
        max_depth: 1,
        ..BlueshiftConfig::default()
    })
    .choose_action(&game)
    .unwrap();
    let queen_grab =
        matches!(squares(decision.action), Some(((7, 4), to)) if to == (4, 4) || to == (5, 6));
    assert!(
        !queen_grab,
        "{:?} value {:?}",
        decision.action, decision.root_value
    );
}

#[test]
fn royal_safety_counts_the_same_hanging_royals() {
    for seed in 0..60 {
        let game = random_opening(
            Ruleset::Multiverse,
            seed,
            10 + usize::try_from(seed).unwrap(),
        );
        for color in [Color::White, Color::Black] {
            assert_eq!(
                game.royal_safety(color).hanging,
                game.hanging_royals(color).len(),
                "seed {seed} {color:?}"
            );
        }
    }
}
