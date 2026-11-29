/** Engine analysis of finished games: requesting it, following progress, and the review shown on the boards. */

import { api } from "./api.js";
import { renderGame } from "./board.js";
import { element, errorMessage, escapeHtml, notice } from "./dom.js";
import { formatMove } from "./moves.js";
import { currentGame, state } from "./state.js";
import {
  AnalysedAction,
  AnalysisResult,
  AnalysisStatus,
  CategoryCounts,
  GameAnalyses,
  MoveArrow,
  MoveCategory,
  PlayerAction,
} from "./types.js";
import { highlightKey } from "./visuals.js";

const POLL_MS = 3000;

let analysisPoll: ReturnType<typeof setTimeout> | null = null;

export const CATEGORY_GLYPHS: Record<MoveCategory, string> = {
  brilliant: "!!",
  good: "✓",
  neutral: "·",
  blunder: "??",
};

const CATEGORY_NAMES: Record<MoveCategory, string> = {
  brilliant: "Brilliant",
  good: "Good",
  neutral: "Neutral",
  blunder: "Blunder",
};

const pending = (analysis: AnalysisStatus): boolean =>
  analysis.status === "queued" || analysis.status === "running";

export function stopAnalysisPolling(): void {
  if (analysisPoll !== null) clearTimeout(analysisPoll);
  analysisPoll = null;
}

/** Forgets the previous game's analyses, ready for another game to open. */
export function resetAnalyses(): void {
  stopAnalysisPolling();
  state.analyses = null;
  state.review = { engine: null, focused: null };
  renderAnalysisControls();
}

/**
 * Fetches the open game's analyses and keeps polling while any is queued or
 * running. When one finishes, the review is switched on and announced.
 */
export async function loadAnalyses(gameId: number): Promise<void> {
  stopAnalysisPolling();
  let latest: GameAnalyses;
  try {
    latest = await api<GameAnalyses>(`/api/games/${gameId}/analyses`);
  } catch (error) {
    notice(errorMessage(error), true);
    return;
  }
  if (state.current?.summary.id !== gameId) return;
  applyAnalyses(latest, gameId);
}

function applyAnalyses(latest: GameAnalyses, gameId: number): void {
  const previous = state.analyses;
  state.analyses = latest;
  const finished = latest.analyses.filter(
    (analysis) =>
      analysis.status === "done" &&
      previous?.analyses.some(
        (before) => before.engine === analysis.engine && pending(before),
      ),
  );
  const firstLoad = previous === null;
  const done = latest.analyses.filter((analysis) => analysis.status === "done");
  if (finished[0]) {
    state.review = { engine: finished[0].engine, focused: null };
    notice(`Engine analysis complete (${finished[0].engineName}).`);
  } else if (firstLoad && state.review.engine === null && done.length > 0) {
    // Show the newest finished review when an analysed game opens.
    const newest = done.reduce((a, b) =>
      (b.finishedAt ?? 0) > (a.finishedAt ?? 0) ? b : a,
    );
    state.review = { engine: newest.engine, focused: null };
  }
  const running = latest.analyses.find(pending);
  if (running) {
    notice(
      running.status === "queued"
        ? `Engine analysis (${running.engineName}) is queued.`
        : `Engine analysis (${running.engineName}): ${running.progress}/${running.total || "?"} positions`,
    );
    analysisPoll = setTimeout(() => void loadAnalyses(gameId), POLL_MS);
  }
  const failed = latest.analyses.find(
    (analysis) =>
      analysis.status === "failed" &&
      previous?.analyses.some(
        (before) => before.engine === analysis.engine && pending(before),
      ),
  );
  if (failed)
    notice(
      `Engine analysis (${failed.engineName}) failed: ${failed.error ?? "unknown error"}`,
      true,
    );
  renderAnalysisControls();
  if (finished.length > 0 || firstLoad || failed) renderGame();
}

/** The finished analysis currently drawn on the boards, if any. */
export function shownReview(): AnalysisResult | null {
  const engine = state.review.engine;
  if (!engine) return null;
  return (
    state.analyses?.analyses.find(
      (analysis) => analysis.engine === engine && analysis.status === "done",
    )?.result ?? null
  );
}

/** Updates the toolbar's Analyse button and review selector. */
export function renderAnalysisControls(): void {
  const button = element<HTMLButtonElement>("#analyse-game");
  const finished = state.current?.game.outcome != null;
  button.disabled = !finished;
  button.title = finished
    ? "Ask an engine to review every move of this game"
    : "Engine analysis is available once the game is over";
  const select = element<HTMLSelectElement>("#review-select");
  const done =
    state.analyses?.analyses.filter((analysis) => analysis.status === "done") ??
    [];
  select.hidden = done.length === 0;
  select.replaceChildren(
    new Option("Hide analysis", ""),
    ...done.map((analysis) => new Option(analysis.engineName, analysis.engine)),
  );
  select.value = state.review.engine ?? "";
}

export function chooseReview(engine: string): void {
  state.review = { engine: engine || null, focused: null };
  renderGame();
}

export function openAnalysisDialog(): void {
  const analyses = state.analyses;
  const select = element<HTMLSelectElement>("#analysis-engine");
  const status = (engine: string): AnalysisStatus | undefined =>
    analyses?.analyses.find((analysis) => analysis.engine === engine);
  select.replaceChildren(
    ...(analyses?.engines ?? []).map((engine) => {
      const existing = status(engine.id);
      const label = existing
        ? `${engine.name} (${existing.status})`
        : engine.name;
      return new Option(label, engine.id);
    }),
  );
  const list = element("#analysis-list");
  list.innerHTML =
    analyses && analyses.analyses.length > 0
      ? analyses.analyses
          .map(
            (analysis) =>
              `<li><strong>${escapeHtml(analysis.engineName)}</strong>: ${escapeHtml(describeStatus(analysis))}</li>`,
          )
          .join("")
      : "<li>No analysis has been requested for this game yet.</li>";
  element("#analysis-error").textContent = "";
  element<HTMLButtonElement>("#request-analysis").disabled =
    select.options.length === 0;
  element<HTMLDialogElement>("#analysis-dialog").showModal();
}

function describeStatus(analysis: AnalysisStatus): string {
  switch (analysis.status) {
    case "queued":
      return "queued";
    case "running":
      return `running, ${analysis.progress}/${analysis.total || "?"} positions`;
    case "done":
      return "complete";
    case "failed":
      return `failed (${analysis.error ?? "unknown error"}); request it again to retry`;
  }
}

export async function requestAnalysis(): Promise<void> {
  const gameId = currentGame().summary.id;
  const engine = element<HTMLSelectElement>("#analysis-engine").value;
  try {
    const latest = await api<GameAnalyses>(`/api/games/${gameId}/analyses`, {
      method: "POST",
      body: { engine },
    });
    element<HTMLDialogElement>("#analysis-dialog").close();
    const chosen = latest.analyses.find(
      (analysis) => analysis.engine === engine,
    );
    if (chosen?.status === "done") {
      state.analyses = latest;
      chooseReview(engine);
      renderAnalysisControls();
      notice(`Showing the ${chosen.engineName} analysis.`);
      return;
    }
    stopAnalysisPolling();
    applyAnalyses(latest, gameId);
  } catch (error) {
    element("#analysis-error").textContent = errorMessage(error);
  }
}

/** Analysed moves keyed by the square the piece left, for badges on the boards. */
export function reviewBySource(
  review: AnalysisResult,
): Map<string, { index: number; analysed: AnalysedAction }> {
  const sources = new Map<
    string,
    { index: number; analysed: AnalysedAction }
  >();
  review.actions.forEach((analysed, index) => {
    if (analysed.action.type !== "move") return;
    const key = highlightKey(analysed.action.movement.from);
    if (!sources.has(key)) sources.set(key, { index, analysed });
  });
  return sources;
}

export function describeAction(action: PlayerAction): string {
  return action.type === "move"
    ? formatMove(action.movement)
    : "submit the turn";
}

export function reviewTitle(analysed: AnalysedAction): string {
  const lost = Math.round(analysed.loss * 100);
  const parts = [
    `${CATEGORY_NAMES[analysed.category]}: ${describeAction(analysed.action)}`,
    lost > 0 ? `${lost}% expected score lost` : "no expected score lost",
  ];
  if (analysed.best) parts.push(`Engine: ${describeAction(analysed.best)}`);
  return parts.join(" · ");
}

export function reviewBadge(
  analysed: AnalysedAction,
  index: number,
): HTMLElement {
  const badge = document.createElement("span");
  badge.className = "move-badge";
  badge.dataset.category = analysed.category;
  badge.textContent = CATEGORY_GLYPHS[analysed.category];
  badge.title = reviewTitle(analysed);
  badge.dataset.focused = String(state.review.focused === index);
  badge.onclick = (event) => {
    // The badge sits on a board square; picking it mustn't select the square.
    event.stopPropagation();
    focusReview(state.review.focused === index ? null : index);
  };
  return badge;
}

/** Picks a rated move: its engine alternative is drawn and its square shown. */
export function focusReview(index: number | null, reveal = false): void {
  state.review.focused = index;
  renderGame();
  const review = shownReview();
  const analysed = index === null ? undefined : review?.actions[index];
  if (analysed) notice(reviewTitle(analysed));
  if (reveal && analysed?.action.type === "move") {
    const key = highlightKey(analysed.action.movement.from);
    document.querySelector(`[data-position-key="${key}"]`)?.scrollIntoView({
      block: "nearest",
      inline: "center",
      behavior: "smooth",
    });
  }
}

/** The engine's alternative to the picked move, as an arrow. */
export function reviewArrows(review: AnalysisResult | null): MoveArrow[] {
  const focused = state.review.focused;
  const best =
    focused === null ? null : (review?.actions[focused]?.best ?? null);
  return best?.type === "move"
    ? [{ from: best.movement.from, to: best.movement.to, kind: "engine" }]
    : [];
}

export function reviewSummary(review: AnalysisResult): HTMLElement {
  const summary = document.createElement("div");
  summary.className = "review-summary";
  const counts = (side: string, tally: CategoryCounts): string =>
    `<p><strong>${side}</strong>${(
      ["brilliant", "good", "neutral", "blunder"] as MoveCategory[]
    )
      .map(
        (category) =>
          `<span class="move-badge" data-category="${category}" title="${CATEGORY_NAMES[category]}">${CATEGORY_GLYPHS[category]}</span>${tally[category]}`,
      )
      .join(" ")}</p>`;
  summary.innerHTML = `<h3>${escapeHtml(review.engineName)} review</h3>${counts("White", review.white)}${counts("Black", review.black)}`;
  return summary;
}
