use crate::{
    hash::{board_position_hash, timeline_position_hash},
    move_effects::{en_passant_after_move, promote_if_needed, update_castling_rights},
    notation::{piece_json, position_json},
    *,
};

impl Game {
    /// Creates a fresh game at T0L0 using the selected army and dimension rules.
    #[must_use]
    pub fn new(ruleset: Ruleset) -> Self {
        let mut board = [[None; 8]; 8];
        let (back_rank, pawn) = if ruleset == Ruleset::MultiverseVariant {
            (
                [
                    PieceType::Princess,
                    PieceType::Unicorn,
                    PieceType::Dragon,
                    PieceType::RoyalQueen,
                    PieceType::CommonKing,
                    PieceType::Dragon,
                    PieceType::Unicorn,
                    PieceType::Princess,
                ],
                PieceType::Brawn,
            )
        } else {
            (
                [
                    PieceType::Rook,
                    PieceType::Knight,
                    PieceType::Bishop,
                    PieceType::Queen,
                    PieceType::King,
                    PieceType::Bishop,
                    PieceType::Knight,
                    PieceType::Rook,
                ],
                PieceType::Pawn,
            )
        };

        for x in 0..8 {
            board[0][x] = Some(Piece {
                color: Color::White,
                piece_type: back_rank[x],
            });
            board[1][x] = Some(Piece {
                color: Color::White,
                piece_type: pawn,
            });
            board[6][x] = Some(Piece {
                color: Color::Black,
                piece_type: pawn,
            });
            board[7][x] = Some(Piece {
                color: Color::Black,
                piece_type: back_rank[x],
            });
        }

        let mut game = Self {
            ruleset,
            turn: Color::White,
            timelines: vec![Timeline {
                id: 0,
                row: 0,
                label: "Sacred T0".to_string(),
                owner: TimelineOwner::Neutral,
                accepted: false,
                boards: vec![BoardSnapshot {
                    time: 0,
                    side_to_move: Color::White,
                    board,
                    castling: CastlingRights::new(),
                    en_passant: None,
                    origin: Origin::None,
                    halfmove_clock: 0,
                }],
            }],
            next_timeline_id: 1,
            next_black_timeline_id: -1,
            staged_turn: Vec::new(),
            staged_notation: Vec::new(),
            staged_royal_capture_by: None,
            result: None,
            last_message: "Select a white piece on a latest board.".to_string(),
            position_hash: 0,
            repetition_history: Vec::new(),
            reference: None,
            lean: false,
        };
        game.position_hash = game.recompute_position_hash();
        game.repetition_history.push(game.position_hash);
        game
    }

    #[must_use]
    pub const fn ruleset(&self) -> Ruleset {
        self.ruleset
    }

    /// A copy for search, which only ever plays forward from it.
    ///
    /// Staged moves on the copy, and on copies of it, keep no undo state, notation
    /// or messages: cloning a position mid-turn no longer copies the whole
    /// multiverse once per staged move. Undoing a staged move is refused, and the
    /// copy's messages and [`Game::submitted_present_time`] are not meaningful.
    /// Standard games keep full state, since an illegal move into check is undone.
    #[must_use]
    pub fn for_search(&self) -> Self {
        let mut game = self.clone();
        game.lean = self.ruleset != Ruleset::Standard;
        game
    }

    /// Starts an explicitly selected reference-engine match.
    #[must_use]
    pub fn new_reference(ruleset: Ruleset) -> Self {
        let mut game = Self::new(ruleset);
        if ruleset != Ruleset::Standard {
            game.reference = Some(crate::reference::ReferenceGame::new());
            game.timelines.clear();
            game.refresh_reference(None);
        }
        game
    }

    /// Whether this match uses the reference engine.
    #[must_use]
    pub const fn uses_reference_rules(&self) -> bool {
        self.reference.is_some()
    }

    #[must_use]
    pub const fn turn(&self) -> Color {
        self.turn
    }

    #[must_use]
    pub const fn outcome(&self) -> Option<GameOutcome> {
        self.result
    }

    #[must_use]
    pub fn message(&self) -> &str {
        &self.last_message
    }

    #[must_use]
    pub fn timelines(&self) -> &[Timeline] {
        &self.timelines
    }

    #[must_use]
    pub fn has_staged_moves(&self) -> bool {
        if let Some(reference) = &self.reference {
            return reference.staged();
        }
        !self.staged_turn.is_empty()
    }

    #[must_use]
    pub fn can_submit(&self) -> bool {
        if let Some(reference) = &self.reference {
            return self.result.is_none()
                && reference
                    .actions(self.ruleset)
                    .contains(&PlayerAction::SubmitTurn);
        }
        self.ruleset != Ruleset::Standard
            && !self.staged_turn.is_empty()
            && !self.has_pending_present_board(self.turn)
    }

    /// Returns the moving piece and special-move metadata for notation.
    #[must_use]
    pub fn describe_move(&self, movement: Move) -> Option<MoveDescription> {
        if let Some(reference) = &self.reference {
            return self
                .legal_actions()
                .contains(&PlayerAction::Move { movement })
                .then(|| reference.describe(self.ruleset, movement))
                .flatten();
        }
        let (piece, kind) = self.legal_move_kind(movement.from, movement.to)?;
        Some(MoveDescription {
            piece: piece.piece_type,
            capture: self.captured_piece(movement.to, kind).is_some(),
            castle: matches!(kind, MoveKind::Castle { .. }),
            creates_timeline: matches!(kind, MoveKind::Branch)
                && !self.is_latest_board(movement.to.timeline_id, movement.to.time),
        })
    }

    pub(crate) fn requires_promotion(piece: Piece, to: Position) -> bool {
        matches!(piece.piece_type, PieceType::Pawn | PieceType::Brawn)
            && ((piece.color == Color::White && to.y == 7)
                || (piece.color == Color::Black && to.y == 0))
    }

    /// Applies one move. Standard chess completes the turn immediately; 5D
    /// games retain the move until every board at the Present has advanced.
    pub fn apply_move(&mut self, movement: Move) -> Result<(), MoveError> {
        if self.reference.is_some() {
            return self.apply_reference(PlayerAction::Move { movement });
        }
        if self.result.is_some() {
            return Err(MoveError::GameOver);
        }
        let piece = self.piece_at(movement.from).ok_or(MoveError::IllegalMove)?;
        let promotion_required = Self::requires_promotion(piece, movement.to);
        if promotion_required && movement.promotion.is_none() {
            return Err(MoveError::PromotionRequired);
        }
        if let Some(promotion) = movement.promotion {
            let valid = if piece.piece_type == PieceType::Brawn {
                matches!(
                    promotion,
                    PieceType::RoyalQueen
                        | PieceType::Princess
                        | PieceType::Dragon
                        | PieceType::Unicorn
                )
            } else {
                matches!(
                    promotion,
                    PieceType::Queen | PieceType::Rook | PieceType::Bishop | PieceType::Knight
                )
            };
            if !promotion_required || !valid {
                return Err(MoveError::InvalidPromotion);
            }
        }
        if self.ruleset == Ruleset::Standard
            && self
                .piece_at(movement.to)
                .is_some_and(|target| Self::is_royal_piece(target.piece_type))
        {
            return Err(MoveError::IllegalMove);
        }
        let mover = self.turn;
        if self.apply_move_coords(movement.from, movement.to) == 0 {
            return Err(MoveError::IllegalMove);
        }
        if self.ruleset == Ruleset::Standard && self.is_in_check(mover) {
            let checkpoint = self
                .staged_turn
                .pop()
                .expect("applied move staged its checkpoint");
            self.restore(checkpoint);
            return Err(MoveError::IllegalMove);
        }
        if let Some(promoted) = movement.promotion {
            self.replace_moved_piece(movement, promoted);
        }
        if self.ruleset != Ruleset::Standard {
            if let Some(winner) = self.staged_royal_capture_by {
                self.staged_turn.clear();
                self.staged_notation.clear();
                self.staged_royal_capture_by = None;
                self.result = Some(GameResult {
                    winner: Some(winner),
                    reason: GameResultReason::RoyalCapture,
                });
                self.last_message = format!("{} wins by royal capture.", winner.capitalized());
                return Ok(());
            }
        }
        if self.ruleset == Ruleset::Standard && self.submit_turn_raw() == 0 {
            return Err(MoveError::CannotSubmit);
        }
        Ok(())
    }

    pub fn validate_move(&self, movement: Move) -> Result<(), MoveError> {
        if self
            .legal_actions()
            .contains(&PlayerAction::Move { movement })
        {
            Ok(())
        } else {
            Err(MoveError::IllegalMove)
        }
    }

    fn replace_moved_piece(&mut self, movement: Move, promoted: PieceType) {
        for timeline in &mut self.timelines {
            if let Some(board) = timeline.boards.last_mut() {
                if matches!(&board.origin, Origin::Move { from, to, .. } if *from == movement.from && *to == movement.to)
                {
                    if let Some(piece) =
                        board.board[movement.to.y as usize][movement.to.x as usize].as_mut()
                    {
                        piece.piece_type = promoted;
                    }
                }
            }
        }
        self.position_hash = self.recompute_position_hash();
    }

    pub fn apply_action(&mut self, action: PlayerAction) -> Result<(), MoveError> {
        match action {
            PlayerAction::Move { movement } => self.apply_move(movement),
            PlayerAction::SubmitTurn => self.submit_turn(),
        }
    }

    pub fn submit_turn(&mut self) -> Result<(), MoveError> {
        if self.reference.is_some() {
            return self.apply_reference(PlayerAction::SubmitTurn);
        }
        (self.submit_turn_raw() == 1)
            .then_some(())
            .ok_or(MoveError::CannotSubmit)
    }

    pub fn undo_staged_move(&mut self) -> Result<(), MoveError> {
        if self.reference.is_some() {
            return self.undo_reference();
        }
        if self.lean {
            return Err(MoveError::IllegalMove);
        }
        (self.undo_staged_move_raw() == 1)
            .then_some(())
            .ok_or(MoveError::IllegalMove)
    }

    pub fn concede(&mut self, side: Color) -> Result<(), MoveError> {
        if self.result.is_some() {
            return Err(MoveError::GameOver);
        }
        self.result = Some(GameOutcome {
            winner: Some(side.opposite()),
            reason: OutcomeReason::Concession,
        });
        self.last_message = format!("{} resigned.", side.capitalized());
        Ok(())
    }

    /// Zobrist-style hash of every timeline and board, maintained incrementally.
    ///
    /// Suitable as a transposition-table key; it does not include the side to move.
    pub fn position_hash(&self) -> u64 {
        self.position_hash
    }

    /// Royal pieces of either colour that are attacked on present-time boards.
    pub fn checked_royals(&self) -> Vec<Position> {
        if let Some(reference) = &self.reference {
            return reference.checks(self.ruleset);
        }
        self.checked_royal_positions()
    }

    /// Royal pieces of `color` that the opponent attacks on a latest board where the
    /// opponent moves next, so the opponent can take them on its coming turn.
    ///
    /// Mid-turn, these are royals the mover left en prise on a board it has already
    /// played: that board cannot be moved again this turn to save them.
    #[must_use]
    pub fn hanging_royals(&self, color: Color) -> Vec<Position> {
        let opponent = color.opposite();
        self.royal_piece_positions(color)
            .into_iter()
            .filter(|royal| {
                self.timeline(royal.timeline_id)
                    .and_then(|timeline| timeline.boards.last())
                    .is_some_and(|board| board.side_to_move == opponent)
                    && self.is_square_attacked(*royal, opponent)
            })
            .collect()
    }

    /// How exposed `color`'s royals are, from one pass over the opponent's pieces.
    ///
    /// Attacks arriving through time or across timelines count too: those are the
    /// ones a player looking at one board at a time misses.
    #[must_use]
    pub fn royal_safety(&self, color: Color) -> RoyalSafety {
        let [white, black] = self.royal_safety_both();
        match color {
            Color::White => white,
            Color::Black => black,
        }
    }

    /// [`Game::royal_safety`] for White and Black, from one pass over the boards.
    #[must_use]
    pub fn royal_safety_both(&self) -> [RoyalSafety; 2] {
        /// A royal and the squares around it, all on the royal's board.
        struct Zone {
            color: Color,
            royal: Position,
            row: i32,
            /// Pieces on other boards can reach it only when the opponent moves next
            /// on its board, as for moves through time.
            reachable: bool,
            /// The opponent's pieces on the royal's own board, as a range of `pieces`.
            board_pieces: std::ops::Range<usize>,
            /// Attacked squares, indexed by `(dy + 1) * 3 + dx + 1`; the centre is the royal.
            hit: [bool; 9],
        }
        let index = |color: Color| usize::from(color == Color::Black);
        let mut zones = Vec::new();
        // Each side's pieces as (piece, square, timeline row), board by board.
        let mut pieces: [Vec<(Piece, Position, i32)>; 2] = [Vec::new(), Vec::new()];
        for timeline in &self.timelines {
            let Some(board) = timeline.boards.last() else {
                continue;
            };
            let starts = [pieces[0].len(), pieces[1].len()];
            let first_zone = zones.len();
            for (y, rank) in (0..).zip(&board.board) {
                for (x, square) in (0..).zip(rank) {
                    let Some(piece) = *square else {
                        continue;
                    };
                    let position = Position {
                        timeline_id: timeline.id,
                        time: board.time,
                        x,
                        y,
                    };
                    if Self::is_royal_piece(piece.piece_type) {
                        zones.push(Zone {
                            color: piece.color,
                            royal: position,
                            row: timeline.row,
                            reachable: board.side_to_move == piece.color.opposite(),
                            board_pieces: 0..0,
                            hit: [false; 9],
                        });
                    }
                    pieces[index(piece.color)].push((piece, position, timeline.row));
                }
            }
            for zone in &mut zones[first_zone..] {
                let opponent = index(zone.color.opposite());
                zone.board_pieces = starts[opponent]..pieces[opponent].len();
            }
        }
        for zone in &mut zones {
            let opponent = &pieces[index(zone.color.opposite())];
            let attackers = if zone.reachable {
                &opponent[..]
            } else {
                &opponent[zone.board_pieces.clone()]
            };
            for &(piece, from, row) in attackers {
                self.mark_zone_attacks(
                    piece,
                    from,
                    row,
                    zone.royal,
                    zone.row,
                    zone.reachable,
                    &mut zone.hit,
                );
            }
        }
        let mut safety = [RoyalSafety::default(); 2];
        for zone in &zones {
            let side = &mut safety[index(zone.color)];
            for (index, hit) in zone.hit.iter().enumerate() {
                match (*hit, index == 4) {
                    (false, _) => {}
                    (true, true) if zone.reachable => side.hanging += 1,
                    (true, true) => side.checked += 1,
                    (true, false) => side.zone_attacks += 1,
                }
            }
        }
        safety
    }

    /// Marks the squares of a royal's zone that `piece` at `from` attacks.
    ///
    /// The 4D offset rules most pieces out for the whole zone before any full
    /// attack test and its board lookups: leapers reach at most two steps along any
    /// axis, and sliders move along lines where every axis they use advances equally.
    #[allow(clippy::too_many_arguments)]
    fn mark_zone_attacks(
        &self,
        piece: Piece,
        from: Position,
        from_row: i32,
        royal: Position,
        royal_row: i32,
        reachable: bool,
        hit: &mut [bool; 9],
    ) {
        let same_board = royal.timeline_id == from.timeline_id && royal.time == from.time;
        if !same_board && !reachable {
            return;
        }
        let mut time = royal.time - from.time;
        if !same_board && time % 2 == 0 {
            time /= 2;
        }
        let (rows, time) = ((royal_row - from_row).abs(), time.abs());
        let (dx, dy) = (royal.x - from.x, royal.y - from.y);
        let leaper = matches!(
            piece.piece_type,
            PieceType::Pawn
                | PieceType::Brawn
                | PieceType::Knight
                | PieceType::King
                | PieceType::CommonKing
        );
        // Whole-zone rejection: every square shares the royal's board, so the
        // timeline and time steps are fixed and only x and y vary by one.
        if leaper {
            if rows.max(time) > 2 || dx.abs() > 3 || dy.abs() > 3 {
                return;
            }
        } else if rows != 0 || time != 0 {
            if rows != 0 && time != 0 && rows != time {
                return;
            }
            let k = rows.max(time);
            let fits = |d: i32| {
                (-1..=1).any(|a: i32| {
                    let step = (d + a).abs();
                    step == 0 || step == k
                })
            };
            if !fits(dx) || !fits(dy) {
                return;
            }
        }
        for dy_zone in -1..=1 {
            for dx_zone in -1..=1 {
                let index = usize::try_from((dy_zone + 1) * 3 + dx_zone + 1).unwrap_or(0);
                let target = Position {
                    x: royal.x + dx_zone,
                    y: royal.y + dy_zone,
                    ..royal
                };
                if hit[index] || !Self::in_bounds(target.x, target.y) {
                    continue;
                }
                let steps = [
                    (target.x - from.x).abs(),
                    (target.y - from.y).abs(),
                    rows,
                    time,
                ];
                let longest = steps.into_iter().max().unwrap_or(0);
                let possible = if leaper {
                    longest <= 2
                } else {
                    steps.into_iter().all(|step| step == 0 || step == longest)
                };
                if possible && self.attacks_square(piece, from, target) {
                    hit[index] = true;
                }
            }
        }
    }

    pub(crate) fn turn_color(&self) -> Color {
        self.turn
    }

    pub(crate) fn position_key(&self) -> String {
        format!("{:016x}", self.position_hash)
    }

    pub(crate) fn timeline(&self, timeline_id: i32) -> Option<&Timeline> {
        self.timelines
            .iter()
            .find(|timeline| timeline.id == timeline_id)
    }

    pub(crate) fn timeline_mut(&mut self, timeline_id: i32) -> Option<&mut Timeline> {
        self.timelines
            .iter_mut()
            .find(|timeline| timeline.id == timeline_id)
    }

    #[inline]
    pub(crate) fn board(&self, timeline_id: i32, time: i32) -> Option<&BoardSnapshot> {
        let boards = &self.timeline(timeline_id)?.boards;
        if boards.last().is_some_and(|board| board.time == time) {
            return boards.last();
        }
        boards
            .binary_search_by_key(&time, |board| board.time)
            .ok()
            .map(|index| &boards[index])
    }

    pub(crate) fn latest_time(&self, timeline_id: i32) -> Option<i32> {
        self.timeline(timeline_id)?
            .boards
            .last()
            .map(|board| board.time)
    }

    pub(crate) fn is_latest_board(&self, timeline_id: i32, time: i32) -> bool {
        self.latest_time(timeline_id) == Some(time)
    }

    #[inline]
    pub(crate) fn piece_at(&self, position: Position) -> Option<Piece> {
        if !Self::in_bounds(position.x, position.y) {
            return None;
        }

        self.board(position.timeline_id, position.time)?.board[position.y as usize]
            [position.x as usize]
    }

    pub(crate) fn can_move_to(&self, from: Position, to: Position) -> bool {
        self.legal_move_kind(from, to).is_some()
    }

    #[allow(dead_code)]
    pub(crate) fn pruned_for_evaluation(&self) -> Self {
        let active_timeline_ids: Vec<i32> = self
            .timelines
            .iter()
            .filter(|timeline| self.is_active_timeline(timeline.id))
            .map(|timeline| timeline.id)
            .collect();
        let mut pruned = self.clone_for_search();
        pruned
            .timelines
            .retain(|timeline| active_timeline_ids.contains(&timeline.id));
        pruned
    }

    pub(crate) fn allows_search_move(
        &self,
        from: Position,
        to: Position,
        piece: Piece,
        move_kind: MoveKind,
    ) -> bool {
        if !self.is_active_timeline(from.timeline_id)
            && !self.can_accept_inactive_board(from, piece.color)
        {
            return false;
        }

        if matches!(move_kind, MoveKind::Branch) && !self.is_latest_board(to.timeline_id, to.time) {
            let branch_timeline_id = match piece.color {
                Color::White => self.next_timeline_id,
                Color::Black => self.next_black_timeline_id,
            };
            return self.would_be_active_timeline(branch_timeline_id)
                || Self::is_royal_piece(piece.piece_type);
        }

        true
    }

    pub(crate) fn can_accept_inactive_board(&self, position: Position, color: Color) -> bool {
        if self.ruleset == Ruleset::Standard
            || !self.is_latest_board(position.timeline_id, position.time)
        {
            return false;
        }
        let Some(timeline) = self.timeline(position.timeline_id) else {
            return false;
        };
        !self.is_active_timeline(timeline.id)
            && timeline.owner == TimelineOwner::from_color(color.opposite())
            && timeline
                .boards
                .last()
                .is_some_and(|board| board.side_to_move == color)
    }

    fn accept_inactive_board(&mut self, position: Position, color: Color) -> bool {
        if !self.can_accept_inactive_board(position, color) {
            return false;
        }
        let Some(index) = self
            .timelines
            .iter()
            .position(|timeline| timeline.id == position.timeline_id)
        else {
            return false;
        };
        self.position_hash ^= timeline_position_hash(&self.timelines[index]);
        self.timelines[index].accepted = true;
        self.position_hash ^= timeline_position_hash(&self.timelines[index]);
        true
    }

    pub(crate) fn would_be_active_timeline(&self, timeline_id: i32) -> bool {
        let min_timeline = self
            .timelines
            .iter()
            .map(|timeline| timeline.id)
            .chain(std::iter::once(timeline_id))
            .min()
            .unwrap_or(0);
        let max_timeline = self
            .timelines
            .iter()
            .map(|timeline| timeline.id)
            .chain(std::iter::once(timeline_id))
            .max()
            .unwrap_or(0);
        let active_distance = (-min_timeline).min(max_timeline).max(0) + 1;

        timeline_id.abs() <= active_distance
    }

    // Shared legality gate for UI highlighting, user moves, and AI search. It
    // checks turn ownership, latest-board source rules, optional acceptance of
    // an opposing inactive timeline, destination turn rules for time travel,
    // and friendly occupancy before piece geometry runs.
    pub(crate) fn legal_move_kind(
        &self,
        from: Position,
        to: Position,
    ) -> Option<(Piece, MoveKind)> {
        if !Self::in_bounds(from.x, from.y) || !Self::in_bounds(to.x, to.y) {
            return None;
        }

        let source_board = self.board(from.timeline_id, from.time)?;
        let target_board = self.board(to.timeline_id, to.time)?;
        let piece = self.piece_at(from)?;
        let same_board = from.timeline_id == to.timeline_id && from.time == to.time;
        let accepts_timeline = self.can_accept_inactive_board(from, piece.color);

        if (!accepts_timeline
            && (!self.is_active_timeline(from.timeline_id) || !self.is_present_source_board(from)))
            || !self.is_latest_board(from.timeline_id, from.time)
            || source_board.side_to_move != self.turn
            || piece.color != self.turn
        {
            return None;
        }

        if !same_board && target_board.side_to_move != piece.color {
            return None;
        }

        if self
            .piece_at(to)
            .is_some_and(|target| target.color == piece.color)
        {
            return None;
        }

        self.move_kind_for(piece, from, to)
            .map(|kind| (piece, kind))
    }

    /// Geometry and destination validation for search generators that have
    /// already proved the source is active, latest, present, and owned by the
    /// side to move.
    pub(crate) fn legal_move_kind_from_valid_source(
        &self,
        from: Position,
        to: Position,
        piece: Piece,
    ) -> Option<MoveKind> {
        if !Self::in_bounds(to.x, to.y) {
            return None;
        }
        let target_board = self.board(to.timeline_id, to.time)?;
        let same_board = from.timeline_id == to.timeline_id && from.time == to.time;
        if !same_board && target_board.side_to_move != piece.color {
            return None;
        }
        if target_board.board[to.y as usize][to.x as usize]
            .is_some_and(|target| target.color == piece.color)
        {
            return None;
        }
        self.move_kind_for(piece, from, to)
    }

    #[allow(dead_code)]
    pub(crate) fn legal_targets_json(&self, from: Position) -> String {
        let mut targets = Vec::new();

        for timeline in &self.timelines {
            for board in &timeline.boards {
                for y in 0..8 {
                    for x in 0..8 {
                        let to = Position {
                            timeline_id: timeline.id,
                            time: board.time,
                            x,
                            y,
                        };

                        if self.can_move_to(from, to) {
                            targets.push(position_json(to));
                        }
                    }
                }
            }
        }

        format!("[{}]", targets.join(","))
    }

    #[allow(dead_code)]
    pub(crate) fn legal_selection_json(&self, from: Position) -> String {
        let source = self
            .board(from.timeline_id, from.time)
            .and_then(|board| {
                let piece = self.piece_at(from)?;
                ((self.can_accept_inactive_board(from, piece.color)
                    || (self.is_active_timeline(from.timeline_id)
                        && self.is_present_source_board(from)))
                    && self.is_latest_board(from.timeline_id, from.time)
                    && board.side_to_move == self.turn
                    && piece.color == self.turn)
                    .then_some(piece)
            })
            .map_or_else(
                || "null".to_string(),
                |piece| {
                    format!(
                        "{{\"timelineId\":{},\"time\":{},\"x\":{},\"y\":{},\"piece\":{}}}",
                        from.timeline_id,
                        from.time,
                        from.x,
                        from.y,
                        piece_json(&Some(piece))
                    )
                },
            );

        format!(
            "{{\"source\":{source},\"targets\":{}}}",
            self.legal_targets_json(from)
        )
    }

    pub(crate) fn is_present_source_board(&self, from: Position) -> bool {
        self.present_time() == Some(from.time)
    }

    #[allow(dead_code)]
    fn apply_move_coords(&mut self, from: Position, to: Position) -> i32 {
        let Some((piece, move_kind)) = self.legal_move_kind(from, to) else {
            self.last_message = "Illegal move.".to_string();
            return 0;
        };

        // Moves are staged until submit_turn accepts the whole turn. This allows
        // a side to make the multiple moves needed to advance the present line.
        let captured = self.captured_piece(to, move_kind);
        if self.lean {
            self.staged_turn.push(self.checkpoint());
            self.record_staged_capture(piece.color, captured);
            self.apply_move_unchecked(from, to, piece, move_kind);
            return 1;
        }
        let notation = self.move_notation(piece, from, to, move_kind);
        self.staged_turn.push(self.checkpoint());
        self.record_staged_capture(piece.color, captured);
        self.apply_move_unchecked(from, to, piece, move_kind);
        self.staged_notation
            .push(self.finish_move_notation(notation, piece.color));
        self.last_message = self.move_message(
            piece,
            from,
            to,
            matches!(
                move_kind,
                MoveKind::Standard | MoveKind::Castle { .. } | MoveKind::EnPassant { .. }
            ),
        );
        1
    }

    pub(crate) fn clone_for_search(&self) -> Self {
        self.clone()
    }

    // Capture enough state to undo one staged move.
    #[allow(dead_code)]
    pub(crate) fn checkpoint(&self) -> GameCheckpoint {
        if self.lean {
            return GameCheckpoint {
                turn: self.turn,
                timelines: Vec::new(),
                next_timeline_id: self.next_timeline_id,
                next_black_timeline_id: self.next_black_timeline_id,
                staged_notation: Vec::new(),
                staged_royal_capture_by: self.staged_royal_capture_by,
                last_message: String::new(),
                position_hash: self.position_hash,
            };
        }
        GameCheckpoint {
            turn: self.turn,
            timelines: self.timelines.clone(),
            next_timeline_id: self.next_timeline_id,
            next_black_timeline_id: self.next_black_timeline_id,
            staged_notation: self.staged_notation.clone(),
            staged_royal_capture_by: self.staged_royal_capture_by,
            last_message: self.last_message.clone(),
            position_hash: self.position_hash,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn restore(&mut self, checkpoint: GameCheckpoint) {
        self.turn = checkpoint.turn;
        self.timelines = checkpoint.timelines;
        self.next_timeline_id = checkpoint.next_timeline_id;
        self.next_black_timeline_id = checkpoint.next_black_timeline_id;
        self.staged_notation = checkpoint.staged_notation;
        self.staged_royal_capture_by = checkpoint.staged_royal_capture_by;
        self.last_message = checkpoint.last_message;
        self.position_hash = checkpoint.position_hash;
    }

    #[allow(dead_code)]
    fn undo_staged_move_raw(&mut self) -> i32 {
        let Some(checkpoint) = self.staged_turn.pop() else {
            self.last_message = "No staged move to undo.".to_string();
            return 0;
        };

        self.restore(checkpoint);
        self.last_message = if self.staged_turn.is_empty() {
            format!("{} to move.", self.turn.capitalized())
        } else {
            "Undid staged move.".to_string()
        };
        1
    }

    #[allow(dead_code)]
    fn submit_turn_raw(&mut self) -> i32 {
        if self.staged_turn.is_empty() {
            self.last_message = "Make at least one move before submitting.".to_string();
            return 0;
        }

        // Turn passing follows the present line, not a simple alternating
        // single-move clock. The player keeps moving until the earliest active
        // latest board is now waiting for the opponent.
        let Some(present_side) = self.present_board().map(|board| board.side_to_move) else {
            self.last_message = "No active present board.".to_string();
            return 0;
        };

        if let Some(winner) = self.staged_royal_capture_by {
            self.turn = present_side;
            self.staged_turn.clear();
            self.staged_notation.clear();
            self.staged_royal_capture_by = None;
            self.result = Some(GameResult {
                winner: Some(winner),
                reason: GameResultReason::RoyalCapture,
            });
            self.last_message = format!("{} wins by royal capture.", winner.capitalized());
            return 1;
        }

        if self.has_pending_present_board(self.turn) {
            self.last_message =
                "Make moves until the present line reaches the opponent's turn.".to_string();
            return 0;
        }

        if self.ruleset == Ruleset::Standard && self.is_in_check(self.turn) {
            self.last_message =
                "The turn cannot be submitted while a royal piece is in check.".to_string();
            return 0;
        }

        self.turn = present_side;
        self.staged_turn.clear();
        self.staged_notation.clear();
        self.staged_royal_capture_by = None;

        if self.ruleset == Ruleset::Standard {
            self.repetition_history.push(self.position_hash);
        }

        if self.ruleset == Ruleset::Standard && self.is_checkmate(self.turn) {
            let winner = self.turn.opposite();
            self.result = Some(GameResult {
                winner: Some(winner),
                reason: GameResultReason::Checkmate,
            });
            self.last_message = format!("{} wins by checkmate.", winner.capitalized());
            return 1;
        }

        if self.ruleset == Ruleset::Standard
            && self
                .present_board()
                .is_some_and(|board| board.halfmove_clock >= 100)
        {
            self.result = Some(GameResult {
                winner: None,
                reason: GameResultReason::FiftyMoveRule,
            });
            self.last_message = "Draw by the fifty-move rule.".to_string();
            return 1;
        }

        if self.ruleset == Ruleset::Standard && self.has_insufficient_material() {
            self.result = Some(GameResult {
                winner: None,
                reason: GameResultReason::InsufficientMaterial,
            });
            self.last_message = "Draw by insufficient material.".to_string();
            return 1;
        }

        if self.ruleset == Ruleset::Standard && self.has_threefold_repetition() {
            self.result = Some(GameResult {
                winner: None,
                reason: GameResultReason::ThreefoldRepetition,
            });
            self.last_message = "Stalemate by threefold repetition.".to_string();
            return 1;
        }

        if self.ruleset == Ruleset::Standard && self.is_standard_stalemate(self.turn) {
            self.result = Some(GameResult {
                winner: None,
                reason: GameResultReason::Stalemate,
            });
            self.last_message = "Stalemate.".to_string();
            return 1;
        }

        let suffix = if self.is_in_check(self.turn) {
            " Check."
        } else {
            ""
        };
        self.last_message = format!("{} to move.{}", self.turn.capitalized(), suffix);
        1
    }

    pub(crate) fn has_threefold_repetition(&self) -> bool {
        const SMALL_REPETITION_HISTORY: usize = 24;
        self.timelines.iter().any(|timeline| {
            if timeline.boards.len() <= SMALL_REPETITION_HISTORY {
                for (index, board) in timeline.boards.iter().enumerate() {
                    let key = Self::board_repetition_key_array(board);
                    let mut count = 1;
                    for later in &timeline.boards[index + 1..] {
                        if Self::board_repetition_key_array(later) == key {
                            count += 1;
                            if count >= 3 {
                                return true;
                            }
                        }
                    }
                }
                return false;
            }
            let mut counts = std::collections::HashMap::new();
            timeline.boards.iter().any(|board| {
                let count = counts
                    .entry(Self::board_repetition_key_array(board))
                    .or_insert(0);
                *count += 1;
                *count >= 3
            })
        })
    }

    fn has_insufficient_material(&self) -> bool {
        let Some(board) = self.present_board() else {
            return false;
        };
        let non_royals = board
            .board
            .iter()
            .enumerate()
            .flat_map(|(y, rank)| {
                rank.iter().enumerate().filter_map(move |(x, piece)| {
                    piece
                        .filter(|piece| !Self::is_royal_piece(piece.piece_type))
                        .map(|piece| (piece, x, y))
                })
            })
            .collect::<Vec<_>>();
        if non_royals.is_empty()
            || (non_royals.len() == 1
                && matches!(
                    non_royals[0].0.piece_type,
                    PieceType::Bishop | PieceType::Knight
                ))
        {
            return true;
        }
        let bishop_square_color = (non_royals[0].1 + non_royals[0].2) % 2;
        non_royals.iter().all(|(piece, x, y)| {
            piece.piece_type == PieceType::Bishop && (x + y) % 2 == bishop_square_color
        })
    }

    pub(crate) fn board_repetition_key_array(board: &BoardSnapshot) -> [i32; 70] {
        let mut key = [0; 70];
        key[0] = Self::repetition_color_code(board.side_to_move);
        key[1] = Self::repetition_castling_code(board.castling);
        if let Some(en_passant) = board.en_passant {
            key[2] = en_passant.x;
            key[3] = en_passant.y;
            key[4] = en_passant.captured_x;
            key[5] = en_passant.captured_y;
        } else {
            key[2..6].fill(-1);
        }
        let mut index = 6;
        for row in &board.board {
            for square in row {
                key[index] = Self::repetition_piece_code(*square);
                index += 1;
            }
        }
        key
    }

    pub(crate) fn board_repetition_key(board: &BoardSnapshot) -> Vec<i32> {
        let mut key = Vec::with_capacity(70);
        key.push(Self::repetition_color_code(board.side_to_move));
        key.push(Self::repetition_castling_code(board.castling));
        if let Some(en_passant) = board.en_passant {
            key.extend([
                en_passant.x,
                en_passant.y,
                en_passant.captured_x,
                en_passant.captured_y,
            ]);
        } else {
            key.extend([-1, -1, -1, -1]);
        }
        for row in board.board.iter() {
            for square in row.iter() {
                key.push(Self::repetition_piece_code(*square));
            }
        }
        key
    }

    pub(crate) fn repetition_color_code(color: Color) -> i32 {
        match color {
            Color::White => 0,
            Color::Black => 1,
        }
    }

    pub(crate) fn repetition_piece_type_code(piece_type: PieceType) -> i32 {
        match piece_type {
            PieceType::King => 1,
            PieceType::CommonKing => 2,
            PieceType::Queen => 3,
            PieceType::RoyalQueen => 4,
            PieceType::Princess => 5,
            PieceType::Rook => 6,
            PieceType::Bishop => 7,
            PieceType::Unicorn => 8,
            PieceType::Dragon => 9,
            PieceType::Knight => 10,
            PieceType::Pawn => 11,
            PieceType::Brawn => 12,
        }
    }

    pub(crate) fn repetition_piece_code(piece: Option<Piece>) -> i32 {
        piece.map_or(0, |piece| {
            Self::repetition_piece_type_code(piece.piece_type)
                | (Self::repetition_color_code(piece.color) << 8)
        })
    }

    pub(crate) fn repetition_castling_code(castling: CastlingRights) -> i32 {
        castling.white_kingside as i32
            | ((castling.white_queenside as i32) << 1)
            | ((castling.black_kingside as i32) << 2)
            | ((castling.black_queenside as i32) << 3)
    }

    pub(crate) fn record_staged_capture(&mut self, color: Color, captured: Option<Piece>) {
        if captured.is_some_and(|piece| Self::is_royal_piece(piece.piece_type)) {
            self.staged_royal_capture_by = Some(color);
        }
    }

    pub(crate) fn apply_move_unchecked(
        &mut self,
        from: Position,
        to: Position,
        piece: Piece,
        move_kind: MoveKind,
    ) {
        let source_board = self
            .board(from.timeline_id, from.time)
            .expect("legal move has source board")
            .clone();
        let target_board = self
            .board(to.timeline_id, to.time)
            .expect("legal move has target board")
            .clone();
        let source_row = self
            .timeline(from.timeline_id)
            .expect("legal move has source timeline")
            .row;
        let next_turn = self.turn.opposite();
        let is_branch = matches!(move_kind, MoveKind::Branch);
        let is_capture = self.captured_piece(to, move_kind).is_some();
        let halfmove_clock =
            if matches!(piece.piece_type, PieceType::Pawn | PieceType::Brawn) || is_capture {
                0
            } else {
                source_board.halfmove_clock.saturating_add(1)
            };

        self.accept_inactive_board(from, piece.color);
        if to.timeline_id != from.timeline_id {
            self.accept_inactive_board(to, piece.color);
        }

        if !is_branch {
            // Same-board moves append one successor snapshot and carry forward
            // transient state such as castling rights and en-passant eligibility.
            let mut next_board = source_board.board;
            next_board[from.y as usize][from.x as usize] = None;
            if let MoveKind::EnPassant {
                captured_x,
                captured_y,
            } = move_kind
            {
                next_board[captured_y as usize][captured_x as usize] = None;
            }
            next_board[to.y as usize][to.x as usize] = Some(promote_if_needed(piece, to.y));
            if let MoveKind::Castle {
                rook_from_x,
                rook_to_x,
            } = move_kind
            {
                let rook = next_board[from.y as usize][rook_from_x as usize];
                next_board[from.y as usize][rook_from_x as usize] = None;
                next_board[from.y as usize][rook_to_x as usize] = rook;
            }

            let mut castling = source_board.castling;
            update_castling_rights(&mut castling, piece, from, to, source_board.board);

            self.push_board_snapshot(
                from.timeline_id,
                BoardSnapshot {
                    time: from.time + 1,
                    side_to_move: next_turn,
                    board: next_board,
                    castling,
                    en_passant: en_passant_after_move(piece, from, to, move_kind),
                    origin: Origin::Move {
                        from,
                        to,
                        move_type: move_kind.name().to_string(),
                    },
                    halfmove_clock,
                },
            );
        } else {
            // Time/timeline moves advance the source line without the piece, then
            // place it on the destination. Targeting a historical board creates a
            // new branch owned by the moving color.
            let target_is_historical = !self.is_latest_board(to.timeline_id, to.time);
            let destination_timeline_id = if target_is_historical {
                self.place_timeline(piece.color, source_row)
            } else {
                to.timeline_id
            };

            let mut advanced_source = source_board.board;
            advanced_source[from.y as usize][from.x as usize] = None;
            let mut source_castling = source_board.castling;
            update_castling_rights(&mut source_castling, piece, from, to, source_board.board);
            self.push_board_snapshot(
                from.timeline_id,
                BoardSnapshot {
                    time: from.time + 1,
                    side_to_move: next_turn,
                    board: advanced_source,
                    castling: source_castling,
                    en_passant: None,
                    origin: Origin::Move {
                        from,
                        to,
                        move_type: "source-advance".to_string(),
                    },
                    halfmove_clock,
                },
            );

            let mut branch_board = target_board.board;
            branch_board[to.y as usize][to.x as usize] = Some(promote_if_needed(piece, to.y));
            let mut target_castling = target_board.castling;
            update_castling_rights(&mut target_castling, piece, from, to, target_board.board);
            self.push_board_snapshot(
                destination_timeline_id,
                BoardSnapshot {
                    time: to.time + 1,
                    side_to_move: next_turn,
                    board: branch_board,
                    castling: target_castling,
                    en_passant: None,
                    origin: Origin::Move {
                        from,
                        to,
                        move_type: if target_is_historical {
                            "branch".to_string()
                        } else {
                            "cross-board".to_string()
                        },
                    },
                    halfmove_clock,
                },
            );
        }
    }

    pub(crate) fn place_timeline(&mut self, owner: Color, source_row: i32) -> i32 {
        // White-created ids are positive and black-created ids are negative,
        // matching RULES.md notation while row supplies the visual L-axis.
        let direction = if owner == Color::White { 1 } else { -1 };
        let mut row = source_row + direction;

        while self.timelines.iter().any(|timeline| timeline.row == row) {
            row += direction;
        }

        let id = if owner == Color::White {
            let id = self.next_timeline_id;
            self.next_timeline_id += 1;
            id
        } else {
            let id = self.next_black_timeline_id;
            self.next_black_timeline_id -= 1;
            id
        };
        let timeline = Timeline {
            id,
            row,
            label: format!(
                "{} T{}",
                if owner == Color::White {
                    "White"
                } else {
                    "Black"
                },
                id
            ),
            owner: TimelineOwner::from_color(owner),
            accepted: false,
            boards: Vec::new(),
        };
        self.position_hash ^= timeline_position_hash(&timeline);
        self.timelines.push(timeline);
        id
    }

    pub(crate) fn push_board_snapshot(&mut self, timeline_id: i32, board: BoardSnapshot) {
        self.position_hash ^= board_position_hash(timeline_id, &board);
        self.timeline_mut(timeline_id)
            .expect("timeline exists for appended board")
            .boards
            .push(board);
    }

    pub(crate) fn present_board(&self) -> Option<&BoardSnapshot> {
        // The present line is the earliest latest-board among active timelines.
        // Inactive timelines and multiverse fronts with no piece available for
        // their side to move do not hold the turn hostage. A dormant front can
        // become actionable again if a piece later arrives from another board.
        let active_distance = self.active_timeline_distance();
        self.timelines
            .iter()
            .filter(|timeline| Self::timeline_is_active(timeline, active_distance))
            .filter_map(|timeline| timeline.boards.last())
            .filter(|board| self.board_requires_move(board))
            .min_by_key(|board| board.time)
    }

    pub fn present_time(&self) -> Option<i32> {
        if let Some(reference) = &self.reference {
            return Some(reference.present(self.ruleset, false));
        }
        self.present_board().map(|board| board.time)
    }

    /// Forsyth–Edwards Notation for the current position of a standard chess game, for
    /// talking to orthodox engines. `None` for 5D rulesets, which FEN cannot describe.
    #[must_use]
    pub fn fen(&self) -> Option<String> {
        if self.ruleset != Ruleset::Standard {
            return None;
        }
        let board = self.timelines.first()?.boards.last()?;
        let mut placement = String::new();
        for y in (0..8).rev() {
            let mut empty = 0;
            for x in 0..8 {
                match board.board[y][x] {
                    None => empty += 1,
                    Some(piece) => {
                        if empty > 0 {
                            placement.push(char::from(b'0' + empty));
                            empty = 0;
                        }
                        let letter = match piece.piece_type {
                            PieceType::King => 'k',
                            PieceType::Queen => 'q',
                            PieceType::Rook => 'r',
                            PieceType::Bishop => 'b',
                            PieceType::Knight => 'n',
                            PieceType::Pawn => 'p',
                            _ => return None,
                        };
                        placement.push(if piece.color == Color::White {
                            letter.to_ascii_uppercase()
                        } else {
                            letter
                        });
                    }
                }
            }
            if empty > 0 {
                placement.push(char::from(b'0' + empty));
            }
            if y > 0 {
                placement.push('/');
            }
        }
        let side = if self.turn() == Color::White {
            'w'
        } else {
            'b'
        };
        let rights = board.castling;
        let mut castling = String::new();
        for (allowed, letter) in [
            (rights.white_kingside, 'K'),
            (rights.white_queenside, 'Q'),
            (rights.black_kingside, 'k'),
            (rights.black_queenside, 'q'),
        ] {
            if allowed {
                castling.push(letter);
            }
        }
        if castling.is_empty() {
            castling.push('-');
        }
        let en_passant = board.en_passant.as_ref().map_or_else(
            || "-".to_owned(),
            |square| {
                format!(
                    "{}{}",
                    char::from(b'a' + u8::try_from(square.x).unwrap_or(0)),
                    square.y + 1
                )
            },
        );
        Some(format!(
            "{placement} {side} {castling} {en_passant} {} {}",
            board.halfmove_clock,
            board.time / 2 + 1
        ))
    }

    /// Returns the Present established by the last submitted turn. Staged
    /// moves may temporarily change the rules-engine Present while the player
    /// completes a multiboard turn, but clients should keep displaying this
    /// committed boundary until submission succeeds.
    pub fn submitted_present_time(&self) -> Option<i32> {
        if let Some(reference) = &self.reference {
            return Some(reference.present(self.ruleset, true));
        }
        let timelines = self
            .staged_turn
            .first()
            .map_or(self.timelines.as_slice(), |checkpoint| {
                checkpoint.timelines.as_slice()
            });
        let active_distance = Self::active_timeline_distance_for(timelines);
        timelines
            .iter()
            .filter(|timeline| Self::timeline_is_active(timeline, active_distance))
            .filter_map(|timeline| timeline.boards.last())
            .filter(|board| self.board_requires_move(board))
            .map(|board| board.time)
            .min()
    }

    fn board_requires_move(&self, board: &BoardSnapshot) -> bool {
        self.ruleset == Ruleset::Standard
            || board
                .board
                .iter()
                .flatten()
                .any(|piece| piece.is_some_and(|piece| piece.color == board.side_to_move))
    }

    pub(crate) fn has_pending_present_board(&self, color: Color) -> bool {
        let active_distance = self.active_timeline_distance();
        let mut present_time = None;
        let mut pending = false;
        for timeline in &self.timelines {
            if !Self::timeline_is_active(timeline, active_distance) {
                continue;
            }
            let Some(board) = timeline.boards.last() else {
                continue;
            };
            if !self.board_requires_move(board) {
                continue;
            }
            match present_time {
                None => {
                    present_time = Some(board.time);
                    pending = board.side_to_move == color;
                }
                Some(time) if board.time < time => {
                    present_time = Some(board.time);
                    pending = board.side_to_move == color;
                }
                Some(time) if board.time == time => {
                    pending |= board.side_to_move == color;
                }
                Some(_) => {}
            }
        }
        pending
    }

    pub fn is_active_timeline(&self, timeline_id: i32) -> bool {
        if let Some(reference) = &self.reference {
            return reference.active(self.ruleset, timeline_id);
        }
        let Some(timeline) = self.timeline(timeline_id) else {
            return false;
        };
        Self::timeline_is_active(timeline, self.active_timeline_distance())
    }

    pub(crate) fn active_timeline_distance(&self) -> i32 {
        Self::active_timeline_distance_for(&self.timelines)
    }

    fn active_timeline_distance_for(timelines: &[Timeline]) -> i32 {
        let min_timeline = timelines
            .iter()
            .map(|timeline| timeline.id)
            .min()
            .unwrap_or(0);
        let max_timeline = timelines
            .iter()
            .map(|timeline| timeline.id)
            .max()
            .unwrap_or(0);
        (-min_timeline).min(max_timeline).max(0) + 1
    }

    pub(crate) fn timeline_is_active(timeline: &Timeline, active_distance: i32) -> bool {
        timeline.accepted
            || timeline.owner == TimelineOwner::Neutral
            || timeline.id.abs() <= active_distance
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn position(time: i32, timeline_id: i32, square: &str) -> Position {
        let bytes = square.as_bytes();
        Position {
            timeline_id,
            time,
            x: i32::from(bytes[0] - b'a'),
            y: i32::from(bytes[1] - b'1'),
        }
    }

    fn play(game: &mut Game, time: i32, from: &str, to: &str) {
        game.apply_move(Move::new(position(time, 0, from), position(time, 0, to)))
            .expect("legal move");
    }

    /// Royal safety by brute force: every zone square tested on its own.
    fn royal_safety_by_brute_force(game: &Game, color: Color) -> RoyalSafety {
        let opponent = color.opposite();
        let mut safety = RoyalSafety {
            hanging: game.hanging_royals(color).len(),
            ..RoyalSafety::default()
        };
        for royal in game.royal_piece_positions(color) {
            let owner_moves = game
                .timeline(royal.timeline_id)
                .and_then(|timeline| timeline.boards.last())
                .is_some_and(|board| board.side_to_move == color);
            if owner_moves && game.is_square_attacked(royal, opponent) {
                safety.checked += 1;
            }
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let square = Position {
                        x: royal.x + dx,
                        y: royal.y + dy,
                        ..royal
                    };
                    if (dx, dy) != (0, 0)
                        && Game::in_bounds(square.x, square.y)
                        && game.is_square_attacked(square, opponent)
                    {
                        safety.zone_attacks += 1;
                    }
                }
            }
        }
        safety
    }

    #[test]
    fn royal_safety_matches_brute_force_through_random_multiverse_games() {
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let (mut checked, mut branched) = (0, 0);
        for _ in 0..40 {
            let mut game = Game::new(Ruleset::Multiverse);
            for _ in 0..60 {
                for color in [Color::White, Color::Black] {
                    assert_eq!(
                        game.royal_safety(color),
                        royal_safety_by_brute_force(&game, color)
                    );
                    checked += 1;
                }
                if game.timelines().len() > 2 {
                    branched += 1;
                }
                let actions = game.legal_actions();
                if actions.is_empty() {
                    break;
                }
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let action = actions[(seed % actions.len() as u64) as usize];
                let mut next = game.clone();
                next.apply_action(action).expect("legal action");
                if next.outcome().is_some() {
                    break;
                }
                game = next;
            }
        }
        assert!(checked > 1000);
        // Cross-timeline attacks are what the fast path must not miss.
        assert!(
            branched > 200,
            "only {branched} positions with three timelines"
        );
    }

    #[test]
    fn search_copies_play_exactly_like_full_games() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for ruleset in [Ruleset::Multiverse, Ruleset::MultiverseVariant] {
            for _ in 0..20 {
                let mut full = Game::new(ruleset);
                let mut lean = full.for_search();
                for _ in 0..80 {
                    let actions = full.legal_actions();
                    assert_eq!(actions, lean.legal_actions());
                    assert_eq!(full.position_hash(), lean.position_hash());
                    assert_eq!(full.turn(), lean.turn());
                    assert_eq!(full.can_submit(), lean.can_submit());
                    assert_eq!(full.outcome(), lean.outcome());
                    if actions.is_empty() {
                        break;
                    }
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let action = actions[(seed % actions.len() as u64) as usize];
                    full.apply_action(action).expect("legal action");
                    lean.apply_action(action).expect("legal action");
                    // Search clones positions as it goes; so does this.
                    lean = lean.clone();
                }
            }
        }
        let mut lean = Game::new(Ruleset::Multiverse).for_search();
        let action = lean.legal_actions()[0];
        lean.apply_action(action).expect("legal action");
        assert_eq!(lean.undo_staged_move(), Err(MoveError::IllegalMove));
    }

    /// Moves as `legal_actions` generates them, but validating every source in full.
    fn moves_validated_one_by_one(game: &Game) -> std::collections::BTreeSet<(Position, Position)> {
        let mut moves = std::collections::BTreeSet::new();
        for timeline in &game.timelines {
            let Some(board) = timeline.boards.last() else {
                continue;
            };
            for y in 0..8 {
                for x in 0..8 {
                    let from = Position {
                        timeline_id: timeline.id,
                        time: board.time,
                        x,
                        y,
                    };
                    let Some(piece) = game.piece_at(from) else {
                        continue;
                    };
                    game.for_each_piece_candidate_destination(from, piece, |to| {
                        if let Some((piece, kind)) = game.legal_move_kind(from, to)
                            && game.allows_search_move(from, to, piece, kind)
                        {
                            moves.insert((from, to));
                        }
                        true
                    });
                }
            }
        }
        moves
    }

    #[test]
    fn legal_actions_match_moves_validated_one_by_one() {
        let mut seed = 0x1234_5678_9abc_def1_u64;
        let mut positions = 0;
        for ruleset in [Ruleset::Multiverse, Ruleset::MultiverseVariant] {
            for _ in 0..25 {
                let mut game = Game::new(ruleset);
                for _ in 0..80 {
                    let actions = game.legal_actions();
                    let generated = actions
                        .iter()
                        .filter_map(|action| match action {
                            PlayerAction::Move { movement } => Some((movement.from, movement.to)),
                            PlayerAction::SubmitTurn => None,
                        })
                        .collect::<std::collections::BTreeSet<_>>();
                    assert_eq!(generated, moves_validated_one_by_one(&game));
                    positions += 1;
                    if actions.is_empty() {
                        break;
                    }
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let action = actions[(seed % actions.len() as u64) as usize];
                    let mut next = game.clone();
                    next.apply_action(action).expect("legal action");
                    if next.outcome().is_some() {
                        break;
                    }
                    game = next;
                }
            }
        }
        assert!(positions > 1000);
    }

    #[test]
    fn fen_describes_standard_positions() {
        let mut game = Game::new(Ruleset::Standard);
        assert_eq!(
            game.fen().as_deref(),
            Some("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        );
        play(&mut game, 0, "e2", "e4");
        assert_eq!(
            game.fen().as_deref(),
            Some("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
        );
        play(&mut game, 1, "g8", "f6");
        play(&mut game, 2, "e1", "e2");
        assert_eq!(
            game.fen().as_deref(),
            Some("rnbqkb1r/pppppppp/5n2/8/4P3/8/PPPPKPPP/RNBQ1BNR b kq - 2 2")
        );
        assert_eq!(Game::new(Ruleset::Multiverse).fen(), None);
    }

    #[test]
    fn standard_opening_has_twenty_moves_and_advances_immediately() {
        let mut game = Game::new(Ruleset::Standard);
        assert_eq!(game.legal_actions().len(), 20);
        assert!(!game.legal_actions().contains(&PlayerAction::SubmitTurn));
        play(&mut game, 0, "e2", "e4");
        assert_eq!(game.turn(), Color::Black);
        assert_eq!(game.present_time(), Some(1));
        assert!(!game.has_staged_moves());
    }

    #[test]
    fn rejected_standard_move_restores_the_complete_state() {
        let mut game = Game::new(Ruleset::Standard);
        play(&mut game, 0, "d2", "d4");
        play(&mut game, 1, "e7", "e5");
        play(&mut game, 2, "a2", "a3");
        play(&mut game, 3, "f8", "b4");
        let before = serde_json::to_value(&game).unwrap();
        let ignored_check = Move::new(position(4, 0, "a3"), position(4, 0, "a4"));
        assert_eq!(game.apply_move(ignored_check), Err(MoveError::IllegalMove));
        assert_eq!(serde_json::to_value(&game).unwrap(), before);
    }

    #[test]
    fn fools_mate_is_recognized_as_checkmate() {
        let mut game = Game::new(Ruleset::Standard);
        play(&mut game, 0, "f2", "f3");
        play(&mut game, 1, "e7", "e5");
        play(&mut game, 2, "g2", "g4");
        play(&mut game, 3, "d8", "h4");
        assert_eq!(
            game.outcome(),
            Some(GameOutcome {
                winner: Some(Color::Black),
                reason: OutcomeReason::Checkmate
            })
        );
        assert!(game.legal_actions().is_empty());
    }

    #[test]
    fn standard_opening_perft_through_depth_three() {
        fn perft(game: &Game, depth: u8) -> usize {
            let actions = game.legal_actions();
            if depth == 1 {
                return actions.len();
            }
            actions
                .into_iter()
                .map(|action| {
                    let mut child = game.clone();
                    child
                        .apply_action(action)
                        .expect("generated action must apply");
                    perft(&child, depth - 1)
                })
                .sum()
        }

        let game = Game::new(Ruleset::Standard);
        assert_eq!(perft(&game, 1), 20);
        assert_eq!(perft(&game, 2), 400);
        assert_eq!(perft(&game, 3), 8_902);
    }

    #[test]
    fn en_passant_removes_the_pawn_that_was_passed() {
        let mut game = Game::new(Ruleset::Standard);
        play(&mut game, 0, "e2", "e4");
        play(&mut game, 1, "a7", "a6");
        play(&mut game, 2, "e4", "e5");
        play(&mut game, 3, "d7", "d5");
        play(&mut game, 4, "e5", "d6");
        let board = game.present_board().expect("board");
        assert!(board.board[4][3].is_none());
        assert_eq!(
            board.board[5][3],
            Some(Piece {
                color: Color::White,
                piece_type: PieceType::Pawn
            })
        );
    }

    #[test]
    fn orthodox_castling_moves_both_king_and_rook() {
        let mut game = Game::new(Ruleset::Standard);
        play(&mut game, 0, "e2", "e4");
        play(&mut game, 1, "a7", "a6");
        play(&mut game, 2, "g1", "f3");
        play(&mut game, 3, "a6", "a5");
        play(&mut game, 4, "f1", "e2");
        play(&mut game, 5, "a5", "a4");
        play(&mut game, 6, "e1", "g1");
        let board = game.present_board().expect("board after castling");
        assert_eq!(
            board.board[0][6],
            Some(Piece {
                color: Color::White,
                piece_type: PieceType::King
            })
        );
        assert_eq!(
            board.board[0][5],
            Some(Piece {
                color: Color::White,
                piece_type: PieceType::Rook
            })
        );
        assert!(board.board[0][4].is_none());
        assert!(board.board[0][7].is_none());
    }

    #[test]
    fn promotion_uses_the_requested_orthodox_piece() {
        let mut game = Game::new(Ruleset::Standard);
        let board = game.timelines[0].boards.last_mut().expect("initial board");
        board.board = [[None; BOARD_SIZE]; BOARD_SIZE];
        board.board[0][4] = Some(Piece {
            color: Color::White,
            piece_type: PieceType::King,
        });
        board.board[7][4] = Some(Piece {
            color: Color::Black,
            piece_type: PieceType::King,
        });
        board.board[6][0] = Some(Piece {
            color: Color::White,
            piece_type: PieceType::Pawn,
        });
        board.castling = CastlingRights {
            white_kingside: false,
            white_queenside: false,
            black_kingside: false,
            black_queenside: false,
        };
        game.position_hash = game.recompute_position_hash();
        let movement = Move {
            from: position(0, 0, "a7"),
            to: position(0, 0, "a8"),
            promotion: Some(PieceType::Knight),
        };
        assert!(
            game.legal_actions()
                .contains(&PlayerAction::Move { movement })
        );
        game.apply_move(movement).expect("promotion");
        assert_eq!(
            game.present_board().expect("board").board[7][0],
            Some(Piece {
                color: Color::White,
                piece_type: PieceType::Knight
            })
        );
    }

    #[test]
    fn five_d_move_to_history_creates_a_owned_timeline() {
        let mut game = Game::new(Ruleset::Multiverse);
        play(&mut game, 0, "g1", "f3");
        game.submit_turn().expect("white turn complete");
        play(&mut game, 1, "g8", "f6");
        game.submit_turn().expect("black turn complete");
        let movement = Move::new(position(2, 0, "f3"), position(0, 0, "d3"));
        assert!(
            game.legal_actions()
                .contains(&PlayerAction::Move { movement })
        );
        game.apply_move(movement).expect("temporal knight move");
        assert_eq!(game.timelines.len(), 2);
        let branch = game.timeline(1).expect("white branch");
        assert_eq!(branch.owner, TimelineOwner::White);
        assert_eq!(branch.boards.last().expect("branch board").time, 1);
    }

    #[test]
    fn opponent_can_accept_an_inactive_timeline_outside_the_present() {
        let mut game = Game::new(Ruleset::Multiverse);
        game.reference = None; // Exercise compatibility with pre-cutover snapshots.
        let mut active_board = game.timelines[0].boards[0].clone();
        active_board.time = 6;
        active_board.side_to_move = Color::Black;
        active_board.board = [[None; BOARD_SIZE]; BOARD_SIZE];
        active_board.board[0][4] = Some(Piece {
            color: Color::White,
            piece_type: PieceType::King,
        });
        active_board.board[7][4] = Some(Piece {
            color: Color::Black,
            piece_type: PieceType::King,
        });
        active_board.board[7][1] = Some(Piece {
            color: Color::Black,
            piece_type: PieceType::Knight,
        });
        active_board.castling = CastlingRights {
            white_kingside: false,
            white_queenside: false,
            black_kingside: false,
            black_queenside: false,
        };
        game.timelines[0].boards = vec![active_board.clone()];
        game.timelines.push(Timeline {
            id: 1,
            row: 1,
            label: "White T1".to_string(),
            owner: TimelineOwner::White,
            accepted: false,
            boards: vec![active_board.clone()],
        });
        let mut inactive_board = active_board;
        inactive_board.time = 4;
        inactive_board.board[7][1] = None;
        game.timelines.push(Timeline {
            id: 2,
            row: 2,
            label: "White T2".to_string(),
            owner: TimelineOwner::White,
            accepted: false,
            boards: vec![inactive_board],
        });
        game.next_timeline_id = 3;
        game.turn = Color::Black;
        game.position_hash = game.recompute_position_hash();

        assert!(game.is_active_timeline(1));
        assert!(!game.is_active_timeline(2));
        assert_eq!(game.present_time(), Some(6));
        let acceptance = Move::new(position(4, 2, "e8"), position(4, 2, "e7"));
        assert!(game.legal_actions().contains(&PlayerAction::Move {
            movement: acceptance
        }));

        let mut arrival_game = game.clone();
        let arrival = Move::new(position(6, 0, "b8"), position(4, 2, "b8"));
        assert!(
            arrival_game
                .legal_actions()
                .contains(&PlayerAction::Move { movement: arrival })
        );
        arrival_game
            .apply_move(arrival)
            .expect("arriving on an inactive opposing timeline accepts it");
        assert!(arrival_game.timeline(2).expect("target timeline").accepted);
        assert!(arrival_game.is_active_timeline(2));
        assert_eq!(
            arrival_game.position_hash,
            arrival_game.recompute_position_hash()
        );

        let mut owner_attempt = game.clone();
        owner_attempt.turn = Color::White;
        for timeline in &mut owner_attempt.timelines {
            timeline
                .boards
                .last_mut()
                .expect("latest board")
                .side_to_move = Color::White;
        }
        owner_attempt.position_hash = owner_attempt.recompute_position_hash();
        assert!(
            !owner_attempt
                .legal_actions()
                .iter()
                .any(|action| matches!(action, PlayerAction::Move { movement } if movement.from.timeline_id == 2)),
            "White cannot accept its own inactive timeline"
        );

        game.apply_move(acceptance)
            .expect("Black accepts White's inactive timeline");
        let accepted = game.timeline(2).expect("accepted timeline");
        assert_eq!(accepted.owner, TimelineOwner::White);
        assert!(accepted.accepted);
        assert!(game.is_active_timeline(2));
        assert_eq!(game.present_time(), Some(5));
        assert_eq!(game.submitted_present_time(), Some(6));
        assert_eq!(game.position_hash, game.recompute_position_hash());
        assert!(game.can_submit());

        let persisted = serde_json::to_string(&game).expect("serialize accepted timeline");
        let loaded: Game = serde_json::from_str(&persisted).expect("deserialize accepted timeline");
        assert!(loaded.timeline(2).expect("loaded timeline").accepted);
        assert!(loaded.is_active_timeline(2));

        game.undo_staged_move().expect("undo timeline acceptance");
        assert!(!game.timeline(2).expect("restored timeline").accepted);
        assert!(!game.is_active_timeline(2));
        assert_eq!(game.present_time(), Some(6));
        assert_eq!(game.position_hash, game.recompute_position_hash());

        game.apply_move(acceptance).expect("accept timeline again");
        game.submit_turn().expect("accepted timeline enters play");
        assert_eq!(game.turn(), Color::White);
        assert!(game.is_active_timeline(2));
        assert_eq!(game.outcome(), None);
    }

    #[test]
    fn staged_temporal_move_keeps_the_submitted_present_until_submission() {
        let mut game = Game::new(Ruleset::Multiverse);
        play(&mut game, 0, "g1", "f3");
        game.submit_turn().expect("white turn complete");
        play(&mut game, 1, "g8", "f6");
        game.submit_turn().expect("black turn complete");
        assert_eq!(game.present_time(), Some(2));
        assert_eq!(game.submitted_present_time(), Some(2));

        game.apply_move(Move::new(position(2, 0, "f3"), position(0, 0, "d3")))
            .expect("temporal knight move");

        assert_eq!(game.present_time(), Some(1));
        assert_eq!(game.submitted_present_time(), Some(2));
        let view = crate::GameView::from_game(&game);
        assert_eq!(view.present_time, Some(1));
        assert_eq!(view.submitted_present_time, Some(2));

        game.submit_turn().expect("temporal turn complete");
        assert_eq!(game.submitted_present_time(), game.present_time());
        assert_eq!(game.submitted_present_time(), Some(1));
    }

    #[test]
    fn kingless_source_front_does_not_cause_a_multiverse_stalemate() {
        let mut game = Game::new(Ruleset::Multiverse);
        game.reference = None; // Exercise compatibility with pre-cutover snapshots.
        let mut source = game.timelines[0].boards[0].clone();
        source.board = [[None; BOARD_SIZE]; BOARD_SIZE];
        source.board[0][4] = Some(Piece {
            color: Color::White,
            piece_type: PieceType::King,
        });
        source.board[7][4] = Some(Piece {
            color: Color::Black,
            piece_type: PieceType::King,
        });
        source.castling = CastlingRights {
            white_kingside: false,
            white_queenside: false,
            black_kingside: false,
            black_queenside: false,
        };
        game.timelines[0].boards = vec![source.clone()];

        let mut parallel = source;
        parallel.board[0][4] = None;
        parallel.board[0][0] = Some(Piece {
            color: Color::White,
            piece_type: PieceType::King,
        });
        parallel.board[7][4] = None;
        parallel.board[7][0] = Some(Piece {
            color: Color::Black,
            piece_type: PieceType::King,
        });
        game.timelines.push(Timeline {
            id: 1,
            row: 1,
            label: "White T1".to_string(),
            owner: TimelineOwner::White,
            accepted: false,
            boards: vec![parallel],
        });
        game.next_timeline_id = 2;
        game.position_hash = game.recompute_position_hash();

        game.apply_move(Move::new(position(0, 0, "e1"), position(0, 1, "f1")))
            .expect("white king crosses to the parallel timeline");
        game.submit_turn().expect("white turn complete");

        game.apply_move(Move::new(position(1, 0, "e8"), position(1, 0, "e7")))
            .expect("black advances the source timeline");
        game.apply_move(Move::new(position(1, 1, "a8"), position(1, 1, "a7")))
            .expect("black advances the parallel timeline");
        game.submit_turn().expect("black turn complete");

        assert_eq!(game.outcome(), None);
        assert_eq!(game.turn(), Color::White);
        assert!(!game.is_standard_stalemate(Color::White));
        assert!(!game.legal_actions().is_empty());

        game.apply_move(Move::new(position(2, 1, "a1"), position(2, 1, "b1")))
            .expect("white can move on the remaining actionable frontier");
        assert!(game.can_submit());
        game.submit_turn()
            .expect("kingless source does not block submit");
        assert_eq!(game.turn(), Color::Black);
        assert_eq!(game.outcome(), None);
    }

    #[test]
    fn multiverse_check_is_informational_until_the_royal_is_captured() {
        let mut game = Game::new(Ruleset::Multiverse);
        game.reference = None; // Exercise compatibility with pre-cutover snapshots.
        let board = game.timelines[0].boards.last_mut().expect("initial board");
        board.board = [[None; BOARD_SIZE]; BOARD_SIZE];
        board.board[0][4] = Some(Piece {
            color: Color::White,
            piece_type: PieceType::King,
        });
        board.board[1][0] = Some(Piece {
            color: Color::White,
            piece_type: PieceType::Pawn,
        });
        board.board[0][7] = Some(Piece {
            color: Color::White,
            piece_type: PieceType::Rook,
        });
        board.board[7][0] = Some(Piece {
            color: Color::Black,
            piece_type: PieceType::King,
        });
        board.board[7][4] = Some(Piece {
            color: Color::Black,
            piece_type: PieceType::Rook,
        });
        board.castling = CastlingRights {
            white_kingside: true,
            white_queenside: false,
            black_kingside: false,
            black_queenside: false,
        };
        game.position_hash = game.recompute_position_hash();

        assert!(game.is_in_check(Color::White));
        let castle_from_check = Move::new(position(0, 0, "e1"), position(0, 0, "g1"));
        assert!(game.legal_actions().contains(&PlayerAction::Move {
            movement: castle_from_check
        }));
        let non_evasion = Move::new(position(0, 0, "a2"), position(0, 0, "a3"));
        assert!(game.legal_actions().contains(&PlayerAction::Move {
            movement: non_evasion
        }));
        game.apply_move(non_evasion)
            .expect("a checked player may make a non-evasion");
        assert!(game.is_in_check(Color::White));
        assert!(game.can_submit());
        game.submit_turn()
            .expect("check does not prevent submission");
        assert_eq!(game.turn(), Color::Black);
        assert_eq!(game.outcome(), None);

        game.apply_move(Move::new(position(1, 0, "e8"), position(1, 0, "e1")))
            .expect("black captures the exposed king");
        assert_eq!(
            game.outcome(),
            Some(GameOutcome {
                winner: Some(Color::Black),
                reason: OutcomeReason::RoyalCapture,
            })
        );
    }

    #[test]
    fn new_5d_games_use_move_first_rules() {
        for ruleset in [Ruleset::Multiverse, Ruleset::MultiverseVariant] {
            let game = Game::new(ruleset);
            assert!(!game.uses_reference_rules());
            assert!(Game::new_reference(ruleset).uses_reference_rules());
        }
    }

    #[test]
    fn reference_multiverse_does_not_apply_threefold_repetition() {
        let mut game = Game::new_reference(Ruleset::Multiverse);
        for (time, from, to) in [
            (0, "g1", "f3"),
            (1, "g8", "f6"),
            (2, "f3", "g1"),
            (3, "f6", "g8"),
            (4, "g1", "f3"),
            (5, "g8", "f6"),
            (6, "f3", "g1"),
            (7, "f6", "g8"),
        ] {
            play(&mut game, time, from, to);
            game.submit_turn().expect("repeated turn remains playable");
        }

        assert_eq!(game.outcome(), None);
        assert_eq!(game.turn(), Color::White);
        assert!(!game.legal_actions().is_empty());
    }

    #[test]
    fn staged_five_d_turn_survives_persistence() {
        let mut game = Game::new_reference(Ruleset::Multiverse);
        play(&mut game, 0, "e2", "e4");
        let json = serde_json::to_string(&game).expect("serialize game");
        let mut loaded: Game = serde_json::from_str(&json).expect("deserialize game");
        assert!(loaded.has_staged_moves());
        assert!(loaded.can_submit());
        loaded.submit_turn().expect("submit persisted turn");
        assert_eq!(loaded.turn(), Color::Black);
    }

    #[test]
    fn optional_front_can_be_played_first_and_restored_mid_turn() {
        let mut game = Game::new_reference(Ruleset::Multiverse);
        play(&mut game, 0, "g1", "f3");
        game.submit_turn().unwrap();
        play(&mut game, 1, "g8", "f6");
        game.submit_turn().unwrap();
        game.apply_move(Move::new(position(2, 0, "f3"), position(0, 0, "d3")))
            .unwrap();
        game.submit_turn().unwrap();
        let optional = Move::new(position(3, 0, "a7"), position(3, 0, "a6"));
        game.apply_move(optional).unwrap();
        assert!(!game.can_submit());
        let saved = serde_json::to_string(&game).unwrap();
        let mut loaded: Game = serde_json::from_str(&saved).unwrap();
        assert_eq!(loaded.legal_actions(), game.legal_actions());
        let continuation = loaded.legal_actions()[0];
        loaded.apply_action(continuation).unwrap();
        assert!(loaded.can_submit());
        loaded.submit_turn().unwrap();
        assert_eq!(loaded.turn(), Color::White);
        game.undo_staged_move().unwrap();
        assert!(
            game.legal_actions()
                .contains(&PlayerAction::Move { movement: optional })
        );
    }

    #[test]
    fn reference_five_d_requires_a_safe_turn() {
        let mut game = Game::new_reference(Ruleset::Multiverse);
        for (time, from, to) in [(0, "e2", "e4"), (1, "d7", "d5"), (2, "f1", "b5")] {
            play(&mut game, time, from, to);
            game.submit_turn().unwrap();
        }
        let bad = Move::new(position(3, 0, "a7"), position(3, 0, "a6"));
        assert!(game.apply_move(bad).is_err());
        play(&mut game, 3, "c7", "c6");
        assert!(game.can_submit());
        game.submit_turn().unwrap();
    }

    #[test]
    fn variant_setup_uses_the_alternate_army_and_royal_queen() {
        let game = Game::new(Ruleset::MultiverseVariant);
        let board = game.present_board().expect("initial board");
        assert_eq!(
            board.board[0][0].expect("piece").piece_type,
            PieceType::Princess
        );
        assert_eq!(
            board.board[0][3].expect("piece").piece_type,
            PieceType::RoyalQueen
        );
        assert_eq!(
            board.board[0][4].expect("piece").piece_type,
            PieceType::CommonKing
        );
        assert_eq!(
            board.board[1][0].expect("piece").piece_type,
            PieceType::Brawn
        );
        assert!(Game::is_royal_piece(PieceType::RoyalQueen));
        assert!(!Game::is_royal_piece(PieceType::CommonKing));
    }

    #[test]
    fn reference_single_action_checks_match_the_full_listing() {
        // Walk seeded random reference games. At every position a fresh clone (no cached
        // choices) must accept exactly what `legal_actions` lists, including near misses.
        for ruleset in [Ruleset::Multiverse, Ruleset::MultiverseVariant] {
            let mut seed = 0x5eed_u64;
            let mut game = Game::new_reference(ruleset);
            for _ in 0..60 {
                if game.outcome().is_some() {
                    break;
                }
                let listed = game.legal_actions();
                let mut probes = listed.clone();
                for action in &listed {
                    if let PlayerAction::Move { movement } = *action {
                        let mut parity = movement;
                        parity.from.time ^= 1;
                        parity.to.time ^= 1;
                        probes.push(PlayerAction::Move { movement: parity });
                        let mut promoted = movement;
                        promoted.promotion = match movement.promotion {
                            Some(_) => None,
                            None => Some(PieceType::Queen),
                        };
                        probes.push(PlayerAction::Move { movement: promoted });
                    }
                }
                probes.push(PlayerAction::SubmitTurn);
                for probe in probes {
                    let fresh = game.clone_without_reference_cache();
                    assert_eq!(
                        fresh.reference.as_ref().unwrap().allows(ruleset, probe),
                        listed.contains(&probe),
                        "{probe:?}"
                    );
                }
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let submit = listed.contains(&PlayerAction::SubmitTurn) && !seed.is_multiple_of(3);
                let action = if submit {
                    PlayerAction::SubmitTurn
                } else {
                    listed[usize::try_from(seed % listed.len() as u64).unwrap()]
                };
                game.apply_action(action).unwrap();
            }
        }
    }
}

/// Exposure of one side's royals; see [`Game::royal_safety`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RoyalSafety {
    /// Royals the opponent attacks on a latest board where it moves next: it can
    /// take them on its coming turn.
    pub hanging: usize,
    /// Royals attacked on their own board where their side moves next: in check, and
    /// bound to answer it this turn.
    pub checked: usize,
    /// Squares next to a royal, on its own board, that the opponent attacks. Each
    /// square counts once however many pieces hit it.
    pub zone_attacks: usize,
}
