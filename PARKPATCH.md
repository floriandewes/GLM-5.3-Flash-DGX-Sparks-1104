# GLM-5.3-Flash rank park

This file is the park and startup behavior on `main` of this checkout. It follows `patches/engine/0017-rank-park.patch`, `scripts/park-peers.sh`, `scripts/config.sh`, and `start.sh`. It does not describe uncommitted `scripts/local.sh` values except where the README already says the served pair sets `PORT=8888` there.

Ranks are spark-sgta (rank 0) and spark-s0 (rank 1). `TF_PARK_RANK_NODES` defaults to `0=spark-sgta,1=spark-s0`. `TF_PARK_NODES` defaults to `spark-sgta,spark-s0`.

## Commits on main

| Commit | Subject |
| --- | --- |
| `be37eec` | Rank park: shed weights on both ranks and keep the NCCL group. |
| `7460df8` | models boot parked and load on request. |
| `bdcc313` | do not time windows on a parked boot. |
| `021c386` | do not size a snapshot from a parked sequence. |
| `b022cf3` | leave room for parked weights before planning KV. |
| `ebf6f40` | park a resident idle recipe before this one loads weights. |
| `ca771d2` | let the smoke test wait out the first parked weight load. |

`bdcc313`, `021c386`, and `b022cf3` only edit `patches/engine/0017-rank-park.patch`.

## Where the code lives

- `patches/engine/0017-rank-park.patch` adds `rank_park.zig` and `rank_park_policy.zig` under the server, `shed` / `boot` / `restore` on the engine, and the `/admin/*` routes.
- `scripts/config.sh` exports the `TF_PARK_*` defaults and `SMOKE_TIMEOUT`.
- `scripts/park-peers.sh` is the start-time handshake. The same file is in the DeepSeek and Inkling checkouts.
- `start.sh` calls `park_peers` after the GPU check and before `check_memory`, the image build, and the weight load.

`scripts/config.sh` defaults `PORT` to `8020`. The handshake does not use that default. It probes GLM on `127.0.0.1:8888`. The README says the served pair's `local.sh` sets `PORT=8888`. `local.sh` is not part of this commit; the park token in it is not recorded here.

## Boot parked

`TF_PARK_BOOT` defaults to `0`. Weights load at boot. `POST /admin/park` sheds the named ranks and leaves the process up. `TF_PARK_WEIGHT_GIB` defaults to `82`. `TF_PARK_AUTO` defaults to `1`. `TF_PARK_HOLDER` defaults to `glm`. `TF_PARK_TOKEN` defaults to empty in `scripts/config.sh`. `TF_PARK_PEERS` defaults to empty there; a running pair sets peers in `local.sh`.

`boot` returns false unless `TF_PARK_BOOT` is exactly `1`. When it is, the rank builds an empty weight shell, sets `e.shell` and clears `e.heavy`, and logs `rank park: rank N booted parked; weights stay on disk until a completion`. Weights stay on disk. `restore` is the load: if the engine is still a shell it drops that shell and loads the checkpoint. `shed` frees the weights, drops kept prompt states, and leaves the process up. The log line is `rank park: rank N shed its weights`.

`parkWeightBytes` reads `TF_PARK_WEIGHT_GIB` and turns a positive number of GiB into bytes. The config comment says the page plan keeps that much free for the weights, about 82 GiB a rank. `MIN_AVAIL_GIB` defaults to `100`. The start comment counts availability as MemAvailable plus the pages parked on the per-CPU lists (`scripts/memavail.sh`).

`SMOKE_TIMEOUT` defaults to `2700` seconds. The config comment says a parked boot is already listening, and the smoke completion is the call that loads the weights, about twenty minutes the first time. `start.sh` gives the smoke `curl` that timeout.

## Admin API

The routes are registered in `routes.zig` from the patch:

| Method | Path | Behavior |
| --- | --- | --- |
| GET | `/admin/resident` | JSON `resident_mask`, `generating`, `lock` |
| POST | `/admin/park` | Shed the named nodes. `reload` is false. |
| POST | `/admin/unpark` | Same body, `reload` true. |
| POST | `/admin/lock` | Take the holder lock. |
| POST | `/admin/unlock` | Release that holder's lock. |

`configured` is true only when `TF_PARK_TOKEN` is non-empty. If it is empty, `gate` answers `404` with `unknown path`. A missing or wrong bearer token answers `401` with `park token required`. The handshake sends `Authorization: Bearer` plus the token.

`GET /admin/resident` returns `{"resident_mask":N,"generating":N,"lock":true|false}`.

`POST /admin/park` reads a JSON body, takes the first array of strings as node names (`{"nodes":["spark-sgta","spark-s0"],"holder":"..."}`), and maps them through `TF_PARK_RANK_NODES`. A body without a nodes array is `400`. An unknown node name is `400`. A bad rank map is `500` (`TF_PARK_RANK_NODES is unset or malformed`).

If `generating` is not 0, or this process already has an admit in `prepare`, `postPark` does not shed. It sends `503` with body `{"error":{"message":"the sparks are busy; retry","type":"server_error"}}` and `Retry-After: 5`. The same `503` is returned when `lockAcquire` fails because another holder still holds the lock. A lock is stale after four hours (`now - held_at > 4 * 60 * 60 * 1000`). The same holder may nest; `depth` counts that.

On success the body is `{"ok":true,"mask":N,"resident_mask":N,"mem_available":N}`. `mem_available` is the byte value parsed from `MemAvailable` in `/proc/meminfo`. A failed `runPark` is `500` (`rank park failed; the process is still up`).

## How start parks a resident idle peer

`park_peers` in `scripts/park-peers.sh` runs on the spark that is starting, against `127.0.0.1`. The peer list is fixed:

| Name | Port |
| --- | --- |
| glm | 8888 |
| inkling | 8889 |
| deepseek | 8890 |
| qwen | 8891 |

A peer is skipped when its name equals `TF_PARK_HOLDER` or its port equals `PORT`. GLM therefore does not park itself. `DRY_RUN=1` or `DRY=1` only logs what it would park.

For each other peer, `park_peer`:

1. `GET /health` with a 3 second cap. Anything other than HTTP 200 is treated as down and skipped. Qwen is in this list; if nothing answers on 8891, start continues.
2. If `/health` is 200 and `TF_PARK_TOKEN` is empty, start fails. The message says the peer is up and cannot be parked. The token is never printed.
3. `GET /admin/resident` with the bearer token, 15 second cap.
   - `404`: the process is up and has no park API. Start fails and tells you to stop it.
   - `401`: the token was rejected. Start fails.
   - Any other non-200: sleep 5 seconds and retry until `TF_PARK_WAIT_S` (default `3600`).
4. `resident_mask == 0` and `generating == 0`: already parked. Done for that peer.
5. `generating != 0`: log that it is serving a request, sleep 5 seconds, and read `/admin/resident` again. This is the wait while the peer is generating. It is not a park call yet.
6. Otherwise `POST /admin/park` with body `{"nodes":["spark-sgta","spark-s0"],"holder":"<TF_PARK_HOLDER>"}` and a 600 second cap. Both ranks are named in one body. The script does not park a single rank.
7. HTTP `503`: read `Retry-After` (default 5 if the header is missing), log `busy; retry in Ns`, sleep that many seconds, and loop.
8. HTTP `200`: require `resident_mask` of `0`. Anything else fails the start. The log says both ranks were parked.
9. Any other code: sleep 5 seconds and retry.
10. If the deadline passes, start fails: the peer was still busy after `TF_PARK_WAIT_S` seconds.

Only after every other live peer is parked does `start.sh` run `check_memory` and load this recipe's weights.

## How a completion waits, and the 503 it returns

`rank_park.prepare` runs at the start of a text POST, before admission. Any error becomes HTTP `503` with `Retry-After: 5` and body `{"error":{"message":"model ranks are parked or the sparks are busy; retry","type":"server_error"}}`. That string is the chat path. The admin path uses the shorter `the sparks are busy; retry`. `finish` drops the admit and releases the lock when the guard was held.

Two modes:

- Park is not enabled (`TF_PARK_TOKEN` empty, or `TF_PARK_NODES` empty). If `TF_PARK_AUTO` is not `"0"` and `TF_PARK_BOOT` is `"1"`, and this process's resident bits are missing the needed mask, and `generating` is 0, `prepare` calls `runPark(missing, true)` and loads those ranks. If `generating` is not 0 it returns `error.Busy`, which is the chat `503` above. It does not ask peers to park in this branch.
- Park is enabled. If `generating` is not 0, `error.Busy` and the chat `503`. Otherwise it takes the lock under `TF_PARK_HOLDER` (the engine's empty-holder fallback string is `glm`). If ranks are missing and `TF_PARK_AUTO` is not `"0"`, it POSTs `/admin/park` to each comma-separated base in `TF_PARK_PEERS`, then reloads the missing ranks. If auto-load is off and ranks are missing, it returns `error.Parked`, which is the same chat `503`. A peer that does not connect is logged (`peer ... is not up; leaving it`) and skipped. A peer `409` or `503` is retried, up to 100 attempts, sleeping 3 seconds between them. The peer POST itself uses an 1800 second client timeout. Any other peer status fails the completion with `PeerParkFailed`.

`scripts/park-peers.sh` honors `Retry-After` by sleeping that many seconds. The in-process peer client sleeps a fixed 3 seconds on `503` or `409` and does not parse `Retry-After`.

## llmodem on gold

llmodem is not in this repo. On gold, `/home/fd/llmodem` commit `91eb844d52062667ed163832d2924a877721fc4e` (`Keep a busy Inkling or Qwen request on the model that was asked for.`) changes `_spark_park_endpoint` so a base URL containing `:8888`, `:8889`, `:8890`, or `:8891` is a Spark park endpoint. `_PARK_WAIT_S` is `600.0` seconds.

In `_forward`, HTTP `503` from one of those endpoints raises `_UpstreamBusy` and reads `Retry-After` (default 5). The handler stays on the requested model. It sleeps `min(15, max(1, Retry-After))` seconds, and shortens that sleep so the wait does not pass 600 seconds. It logs `park wait: <endpoint> still busy for <model>`. When 600 seconds are already used, or the SSE relay has already sent content, it stops waiting (`_park_still_busy`) and does not switch model. A non-Spark upstream still fails over on `503`.

`_gated_spark` also uses `_spark_park_endpoint`. One Spark chat is held on that lock until the call already on a Spark returns. The waiter is not sent upstream and is not given another model. If the remaining park wait is already 0, it takes the same still-busy path.
