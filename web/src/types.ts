/** Shapes of the server API and of client-side view data. */

export type Side = "white" | "black";

export type Ruleset = "standard" | "multiverse" | "multiverse-variant";

export type PieceType =
  | "king"
  | "commonKing"
  | "queen"
  | "royalQueen"
  | "princess"
  | "rook"
  | "bishop"
  | "unicorn"
  | "dragon"
  | "knight"
  | "pawn"
  | "brawn";

export interface User {
  id: number;
  username: string;
  displayName: string;
  isBot: boolean;
  rating: number;
  gamesPlayed: number;
  supportedRulesets?: Ruleset[];
  referenceRules?: boolean;
  /** Present only on the signed-in account. */
  isAdmin?: boolean;
}

/** A queued, running or finished background task, as administrators see it. */
export interface AdminJob {
  id: number;
  kind: string;
  gameId: number | null;
  payload: unknown;
  status: "queued" | "running" | "done" | "failed";
  progress: number;
  total: number;
  error: string | null;
  /** Display name of whoever queued it; null for scheduled tasks. */
  requestedBy: string | null;
  createdAt: number;
  startedAt: number | null;
  finishedAt: number | null;
}

export interface BugReport {
  id: number;
  gameId: number;
  reporter: User;
  gameVersion: number;
  expectedBehavior: string;
  actualBehavior: string;
  gameSummary: unknown;
  gameState: unknown;
  history: unknown;
  serverVersion: string;
  status: "unresolved" | "closed";
  createdAt: number;
  closedAt: number | null;
}

export interface Position {
  timelineId: number;
  time: number;
  x: number;
  y: number;
}

export interface Movement {
  from: Position;
  to: Position;
  promotion?: PieceType;
}

export type PlayerAction =
  { type: "move"; movement: Movement } | { type: "submitTurn" };

export interface ConcedeAction {
  type: "concede";
}

export interface UndoFailedAiAction {
  type: "undoFailedAiAction";
}

export interface UndoStagedMoveAction {
  type: "undoStagedMove";
}

export interface AiDecision {
  action: PlayerAction;
  principalVariation: PlayerAction[];
  rootValue: number | null;
}

export interface Piece {
  color: Side;
  type: PieceType;
}

export interface CastlingRights {
  whiteKingside: boolean;
  whiteQueenside: boolean;
  blackKingside: boolean;
  blackQueenside: boolean;
}

export interface EnPassant {
  x: number;
  y: number;
  capturedX: number;
  capturedY: number;
}

export type BoardOrigin =
  | { type: "none" }
  | {
      type: "move";
      from: Position;
      to: Position;
      move_type: string;
    };

export interface BoardSnapshot {
  time: number;
  sideToMove: Side;
  board: Array<Array<Piece | null>>;
  castling: CastlingRights;
  enPassant: EnPassant | null;
  origin: BoardOrigin;
  halfmoveClock: number;
}

export interface Timeline {
  id: number;
  row: number;
  label: string;
  owner: "neutral" | Side;
  accepted: boolean;
  boards: BoardSnapshot[];
}

export type OutcomeReason =
  | "checkmate"
  | "stalemate"
  | "royal-capture"
  | "threefold-repetition"
  | "fifty-move-rule"
  | "insufficient-material"
  | "no-legal-turn"
  | "concession";

export interface GameView {
  ruleset: Ruleset;
  turn: Side;
  outcome: { winner: Side | null; reason: OutcomeReason } | null;
  message: string;
  timelines: Timeline[];
  legalActions: PlayerAction[];
  canSubmit: boolean;
  hasStagedMoves: boolean;
  presentTime: number | null;
  submittedPresentTime: number | null;
  activeTimelines: number[];
  checkedRoyals: Position[];
}

export interface GameSummary {
  id: number;
  ruleset: Ruleset;
  status: "active" | "finished";
  white: User;
  black: User;
  winnerId: number | null;
  outcomeReason: string | null;
  version: number;
  createdAt: number;
  updatedAt: number;
  finishedAt: number | null;
  /** Lobby listings only: `done` once any engine analysis finished. */
  analysisStatus?: AnalysisStatus["status"];
}

export interface MoveRecord {
  sequence: number;
  actor: User;
  action:
    | PlayerAction
    | ConcedeAction
    | UndoFailedAiAction
    | UndoStagedMoveAction
    | AiDecision;
  createdAt: number;
}

export interface HistoryTurn {
  actor: User;
  entries: MoveRecord[];
}

export interface GameDetail {
  summary: GameSummary;
  game: GameView;
  viewerSide: Side | null;
  history: MoveRecord[];
}

export interface Evaluation {
  sequence: number;
  /** White's advantage on [-1, 1]. */
  whiteScore: number;
  centipawns: number | null;
  winner: Side | null;
  finished: boolean;
  engine: string;
}

export interface BugReportReceipt {
  id: number;
  status: "unresolved" | "closed";
}

export interface Session {
  token: string;
  user: User;
}

export interface AppState {
  token: string | null;
  user: User | null;
  users: User[];
  current: GameDetail | null;
  selected: Position | null;
  poll: ReturnType<typeof setInterval> | null;
  /** Engine analyses of the open game, as last fetched. */
  analyses: GameAnalyses | null;
  /** Which finished analysis is drawn on the boards, and the move picked in it. */
  review: { engine: string | null; focused: number | null };
}

export type MoveCategory = "blunder" | "neutral" | "good" | "brilliant";

export interface AnalysedAction {
  /** History sequence of the rated action. */
  sequence: number;
  side: Side;
  action: PlayerAction;
  category: MoveCategory;
  /** Mover's expected score (0 to 1) before and after. */
  before: number;
  after: number;
  loss: number;
  whiteAfter: number;
  /** The engine's choice, when it differs from the action played. */
  best: PlayerAction | null;
}

export type CategoryCounts = Record<MoveCategory, number>;

export interface AnalysisResult {
  engine: string;
  engineName: string;
  whiteStart: number;
  actions: AnalysedAction[];
  white: CategoryCounts;
  black: CategoryCounts;
}

export interface AnalysisStatus {
  engine: string;
  engineName: string;
  status: "queued" | "running" | "done" | "failed";
  progress: number;
  total: number;
  error: string | null;
  result: AnalysisResult | null;
  requestedAt: number;
  finishedAt: number | null;
}

export interface GameAnalyses {
  engines: { id: string; name: string }[];
  analyses: AnalysisStatus[];
}

export interface ApiOptions extends Omit<RequestInit, "body"> {
  body?: unknown;
}

export type BoardStatus =
  "Optional" | "Required" | "Inactive" | "Future" | "Latest" | "Past";

export type SquareHighlight =
  "arrived" | "move-source" | "move-target" | "check";

export type HighlightMap = Map<string, Set<SquareHighlight>>;

export interface Point {
  x: number;
  y: number;
}

export interface MoveArrow {
  from: Position;
  to: Position;
  /** An engine suggestion rather than a move that was played. */
  kind?: "engine";
}
