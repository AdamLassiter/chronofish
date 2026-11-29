/** Administration views, shown only to administrators: the job queue and bug reports. */

import { api } from "./api.js";
import { renderStaticBoards } from "./board.js";
import { element, errorMessage, escapeHtml, iconButton, show } from "./dom.js";
import { state } from "./state.js";
import { AdminJob, BugReport, GameView } from "./types.js";

type AdminTab = "queue" | "bugs";

const QUEUE_POLL_MS = 5000;

let queuePoll: ReturnType<typeof setTimeout> | null = null;

export function isAdmin(): boolean {
  return state.user?.isAdmin === true;
}

export function openAdmin(tab: AdminTab = "queue"): void {
  if (!isAdmin()) return;
  location.hash = "admin";
  show("admin-view");
  selectAdminTab(tab);
}

export function selectAdminTab(tab: AdminTab): void {
  for (const button of document.querySelectorAll<HTMLButtonElement>(
    "[data-admin-tab]",
  )) {
    const active = button.dataset.adminTab === tab;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
  }
  element("#admin-queue").hidden = tab !== "queue";
  element("#admin-bugs").hidden = tab !== "bugs";
  if (tab === "queue") void loadJobs();
  else void loadBugReports();
}

function stopQueuePolling(): void {
  if (queuePoll !== null) clearTimeout(queuePoll);
  queuePoll = null;
}

/** Fetches the queue, and keeps refreshing it while the Queue tab is showing. */
export async function loadJobs(): Promise<void> {
  stopQueuePolling();
  const status = element("#admin-queue-notice");
  try {
    const jobs = await api<AdminJob[]>("/api/admin/jobs");
    element("#admin-jobs").replaceChildren(...jobs.map(jobRow));
    status.textContent =
      jobs.length === 0
        ? "No tasks have been queued yet."
        : `${jobs.filter((job) => job.status === "running").length} running · ${jobs.filter((job) => job.status === "queued").length} queued · updated ${new Date().toLocaleTimeString()}`;
    status.classList.remove("error");
  } catch (error) {
    status.textContent = errorMessage(error);
    status.classList.add("error");
  }
  if (!element("#admin-view").hidden && !element("#admin-queue").hidden)
    queuePoll = setTimeout(() => void loadJobs(), QUEUE_POLL_MS);
}

function when(seconds: number | null): string {
  return seconds === null ? "—" : new Date(seconds * 1000).toLocaleString();
}

function describeJob(job: AdminJob): string {
  const payload = job.payload as Record<string, unknown> | null;
  if (job.kind === "analysis") {
    const engine = typeof payload?.engine === "string" ? payload.engine : "?";
    return `Engine analysis · game #${job.gameId ?? "?"} · ${engine}`;
  }
  if (job.kind === "tournament") {
    const day = typeof payload?.day === "number" ? payload.day : null;
    const date =
      day === null
        ? ""
        : ` · ${new Date(day * 86_400_000).toISOString().slice(0, 10)}`;
    return `Bot tournament${date}`;
  }
  return job.kind;
}

function jobRow(job: AdminJob): HTMLTableRowElement {
  const row = document.createElement("tr");
  row.dataset.status = job.status;
  const progress =
    job.total > 0
      ? `<progress max="${job.total}" value="${job.progress}"></progress> ${job.progress}/${job.total}`
      : "—";
  row.innerHTML = `
    <td>${job.id}</td>
    <td>${escapeHtml(describeJob(job))}${job.error ? `<div class="error">${escapeHtml(job.error)}</div>` : ""}</td>
    <td><span class="job-status" data-status="${job.status}">${job.status}</span></td>
    <td class="job-progress">${progress}</td>
    <td>${escapeHtml(job.requestedBy ?? "Schedule")}<br><small>${when(job.createdAt)}</small></td>
    <td>${when(job.startedAt)}</td>
    <td>${when(job.finishedAt)}</td>`;
  return row;
}

export async function startTournament(): Promise<void> {
  const status = element("#admin-queue-notice");
  try {
    const { queued } = await api<{ queued: boolean }>("/api/admin/tournament", {
      method: "POST",
    });
    await loadJobs();
    if (!queued)
      status.textContent =
        "A tournament is already queued or running; it wasn't queued again.";
  } catch (error) {
    status.textContent = errorMessage(error);
    status.classList.add("error");
  }
}

export async function loadBugReports(): Promise<void> {
  stopQueuePolling();
  const status = element("#admin-bugs-notice");
  try {
    const reports = await api<BugReport[]>("/api/admin/bugs");
    element("#admin-bug-list").replaceChildren(...reports.map(bugCard));
    status.textContent =
      reports.length === 0
        ? "No unresolved bug reports."
        : `${reports.length} unresolved`;
    status.classList.remove("error");
  } catch (error) {
    status.textContent = errorMessage(error);
    status.classList.add("error");
  }
}

function bugCard(report: BugReport): HTMLElement {
  const card = document.createElement("article");
  card.className = "admin-bug";
  const moves = Array.isArray(report.history) ? report.history.length : 0;
  card.innerHTML = `
    <header>
      <strong>#${report.id}</strong>
      <span>Game #${report.gameId} at version ${report.gameVersion}</span>
      <span>${escapeHtml(report.reporter.displayName)} (${escapeHtml(report.reporter.username)})</span>
      <small>${when(report.createdAt)} · server ${escapeHtml(report.serverVersion)}</small>
    </header>
    <h4>Expected behaviour</h4>
    <p class="bug-text">${escapeHtml(report.expectedBehavior)}</p>
    <h4>Actual behaviour</h4>
    <p class="bug-text">${escapeHtml(report.actualBehavior)}</p>
    <details>
      <summary>Diagnostics (${moves} recorded actions)</summary>
      <pre>${escapeHtml(JSON.stringify(report.gameSummary, null, 2))}</pre>
    </details>
    <div class="admin-bug-actions"></div>`;
  const actions = card.querySelector(".admin-bug-actions");
  const boards = iconButton("boards", "View boards");
  boards.onclick = () => void openBugBoards(report);
  const download = iconButton("download", "Download report JSON");
  download.onclick = () => downloadReport(report);
  const close = iconButton("resolve", "Close report");
  close.classList.add("primary");
  close.onclick = () => void closeReport(report.id, card, close);
  actions?.append(boards, download, close);
  return card;
}

/** Shows the boards as they stood when the bug was reported. */
async function openBugBoards(report: BugReport): Promise<void> {
  const dialog = element<HTMLDialogElement>("#bug-boards-dialog");
  const grid = element("#bug-boards-grid");
  const status = element("#bug-boards-status");
  element("#bug-boards-title").textContent =
    `Bug #${report.id} · game #${report.gameId} at version ${report.gameVersion}`;
  grid.replaceChildren();
  status.textContent = "Loading the captured game…";
  status.classList.remove("error");
  dialog.showModal();
  try {
    const { game } = await api<{ game: GameView }>(
      `/api/admin/bugs/${report.id}/boards`,
    );
    status.textContent = game.outcome
      ? `${game.outcome.winner ?? "Nobody"} won · ${game.outcome.reason}`
      : `${game.turn} to move · ${game.message}`;
    renderStaticBoards(grid, game);
    grid
      .querySelector<HTMLElement>('[data-board="0:0"]')
      ?.scrollIntoView({ block: "center", inline: "start" });
  } catch (error) {
    status.textContent = errorMessage(error);
    status.classList.add("error");
  }
}

function downloadReport(report: BugReport): void {
  const blob = new Blob([JSON.stringify(report, null, 2)], {
    type: "application/json",
  });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `chronofish-bug-${report.id}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 0);
}

async function closeReport(
  id: number,
  card: HTMLElement,
  button: HTMLButtonElement,
): Promise<void> {
  button.disabled = true;
  try {
    await api<BugReport>(`/api/admin/bugs/${id}/close`, { method: "POST" });
    card.remove();
    const remaining = element("#admin-bug-list").childElementCount;
    element("#admin-bugs-notice").textContent =
      remaining === 0
        ? "No unresolved bug reports."
        : `${remaining} unresolved`;
  } catch (error) {
    button.disabled = false;
    element("#admin-bugs-notice").textContent = errorMessage(error);
  }
}
