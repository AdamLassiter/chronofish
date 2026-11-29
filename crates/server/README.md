# Chronofish Server

Serves the browser client and owns accounts, games, history, ratings, and
player reports. The server validates all moves and runs built-in opponents.
Run the following commands from the workspace root.

## Run locally

```sh
cd web
npm ci
npm run build
cd ..
cargo run --release -p chronofish-server
```

The server listens on `127.0.0.1:3000` by default and serves the built browser client at `http://127.0.0.1:3000/app` (and `/`). Static client assets are embedded from `web/dist` under `/assets`. It stores accounts, games, history, Elo, and player bug reports in `chronofish.sqlite3`. Configure it with `CHRONOFISH_ADDR`, `CHRONOFISH_DATABASE`, `CHRONOFISH_AZ_MODEL`, `CHRONOFISH_REFERENCE_AZ_MODEL`, `CHRONOFISH_AZ_SIMULATIONS`, `CHRONOFISH_BLUESHIFT_NODES`, `CHRONOFISH_CARLSEN_ITERATIONS`, `CHRONOFISH_ANALYSIS_MS`, `CHRONOFISH_ANALYSIS_SIMULATIONS`, `CHRONOFISH_TOURNAMENT_HOUR` and `CHRONOFISH_TOURNAMENT` (see [Nightly bot tournament](#nightly-bot-tournament)).

The browser client is server-authoritative. It renders every board in the multiverse, highlights legal planning moves, and records a bot's principal variation with its move for post-game review.

Set `CHRONOFISH_ADMINS` to a comma-separated list of usernames to make those accounts administrators when the server starts (grants are kept in the `users.is_admin` column and aren't revoked by removing a name; set the column to 0 to revoke). A signed-in administrator gets an **Admin** button in the header, opening a Queue view of background tasks (engine analyses and bot tournaments, refreshed every few seconds, with a button to start a tournament) and a Bug reports view (read, download and close reports). Accounts that register later can be granted by restarting the server.

Set `CHRONOFISH_BUG_ADMIN_TOKEN` to a secret random string to also allow scripted bug-report administration. Players submit reports from an open game using their normal session; every report captures the exact internal game state, game summary, full action history with the state after every action, reporter, game and server versions, and the expected and actual behaviour. The management endpoints accept the configured secret as an `Authorization: Bearer` token:

```sh
curl -H "Authorization: Bearer $CHRONOFISH_BUG_ADMIN_TOKEN" \
  http://127.0.0.1:3000/api/admin/bugs
curl -X POST -H "Authorization: Bearer $CHRONOFISH_BUG_ADMIN_TOKEN" \
  http://127.0.0.1:3000/api/admin/bugs/123/close
```

`GET /api/admin/bugs` returns unresolved reports and all captured diagnostic fields. `GET /api/admin/bugs/{id}/boards` returns the captured game state as boards, in the same shape as a game's `game` field (`409` if this server version can no longer read it). `POST /api/admin/bugs/{id}/close` marks one report closed; every `/api/admin/*` endpoint accepts either that token or an administrator's session token, and answers `401` without one and `403` for a player who isn't an administrator. `GET /api/admin/jobs` lists the 200 most recent background tasks.

## Nightly bot tournament

Every night at 04:00 UTC (`CHRONOFISH_TOURNAMENT_HOUR` sets another hour; `CHRONOFISH_TOURNAMENT=off` turns it off) the server queues a round robin. Every loaded bot plays every other once in each ruleset both support, one game at a time, as ordinary rated games between the bot accounts. Each finished game updates both Elo ratings straight away. Colours alternate between pairings and from night to night.

- A game still running after 160 actions is adjudicated: the side ahead by 400 centipawns on the handcrafted evaluation wins, otherwise it is a draw (outcome `ActionLimit`).
- A bot that errors or returns an illegal action forfeits the game (outcome `Forfeit: …`).
- The four Deep Blueshift levels are one engine with rising budgets, so they form a ladder. Against each opponent the weakest level plays first. Once a level wins, every stronger level is credited with a rated win without playing (outcome `LadderAssumed`); a draw or loss sends the next level up to play. This skips most of the slow Hard and Max games.
- Tournaments run on their own worker, so game analyses never wait behind one. Progress is checkpointed after every game: after a restart the tournament carries on, finishing the game it was in the middle of. A night is skipped while the previous tournament is still queued or running.

`POST /api/admin/tournament` with the bug administration token queues one immediately (unless one is already pending).

## Containers

```sh
docker compose up --build
```

The compose example persists SQLite state in a named volume. GitHub and Gitea workflows run formatting, Clippy, tests, the throughput check, build Linux and Windows trainer artifacts, and publish the server image on pushes.

## Built-in opponents

| Bot | Username | Architecture | Starting Elo |
|---|---|---|---|
| Bobby Fissure | `bot-bobby-fissure` | Uniformly random legal actions; the baseline (formerly Raven) | 995 |
| Grabablanca | `bot-grabablanca` | Greedy: the best handcrafted evaluation one action ahead | 1152 |
| Kairos | `bot-kairos` | Alpha-beta over complete 5D turns | 1500 |
| Loki | `bot-loki` | Monte Carlo tree search over complete 5D turns | 1500 |
| Deep Blueshift (easy) | `bot-deep-blueshift-easy` | Deep Blueshift with a 10k-node budget | 1263 |
| Deep Blueshift (medium) | `bot-deep-blueshift-medium` | Deep Blueshift with a 100k-node budget | 1416 |
| Deep Blueshift | `bot-deep-blueshift` | Iterative-deepening alpha-beta with a transposition table, quiescence and a 1M-node budget | 1517 |
| Deepest Blueshift (max) | `bot-deepest-blueshift` | Deep Blueshift with a 10M-node budget; minutes per action | 1500 |
| Monte Carlsen | `bot-monte-carlsen` | UCT tree search with capture-biased random rollouts; no network | 1159 |
| AlphaNow | `bot-alpha-now` | The AlphaZero network's top policy action, with no search | 1034 |
| Chronofish | `bot-chronofish` | AlphaZero MCTS guided by the trained network, with CPU inference | 1500 |

A new bot account starts at the lower bound of its 95% interval from the [standard-chess calibration against Stockfish](../benchmarks/README.md#ratings-on-a-recognised-scale). Using the lower bound keeps new accounts from being overrated while the intervals are still wide. A bot account is reseeded each time the server starts, but only until it plays its first rated game; after that it keeps the rating it has earned. Uncalibrated bots, including Kairos, Loki and Chronofish, start at 1500. The seeds live in `seed_rating` in [the server library](src/lib.rs).

Chronofish and AlphaNow share checkpoint weights for each engine. Kairos and Loki start explicit reference-rules matches. Saved reference matches keep their engine. Default matches use
`models/training/best-v2.json` (`CHRONOFISH_AZ_MODEL`) and reference matches use
`models/training/best-reference-v3.json` (`CHRONOFISH_REFERENCE_AZ_MODEL`). A
network trained on either the CPU or the GPU backend works, since a checkpoint
carries its architecture; the server always runs inference on the CPU.

Chronofish replaces the earlier Chronofish CPU and GPU bots. On startup the
`bot-chronofish-cpu` account is renamed to `bot-chronofish` and keeps its rating
and games. A bot account the server no longer registers, such as
`bot-chronofish-gpu`, stays on the leaderboard with its history but cannot be
challenged.
