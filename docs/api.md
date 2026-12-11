# API

The OpenAPI schema is generated from the app into `services/api/openapi.json`. The TypeScript types in `packages/shared/src/schema.ts` are generated from that schema (`npm run generate` in `packages/shared`). Interactive docs are served at `/docs` while the API is running.

## Authentication

| Endpoint | Purpose |
|---|---|
| `POST /auth/register` | `{email, password ≥ 10 chars, displayName?}` |
| `POST /auth/login` | returns `{accessToken (30 min JWT), refreshToken}` |
| `POST /auth/refresh` | rotates the refresh token; reusing a revoked token revokes the whole session |
| `POST /auth/logout`, `GET /auth/me`, `DELETE /auth/me` | `DELETE` removes all of the user's data |
| `PATCH /auth/me/consent` | `{trainingConsent}`; defaults to false |

Every resource is owner-scoped. Another user's resource returns 404, not 403.

## Projects and captures

- `GET|POST /projects`, `GET|PATCH|DELETE /projects/{id}`
- `POST|GET /projects/{id}/captures`: capture sessions (`images | video | mixed`, device metadata)
- `GET /projects/{id}/observations`, `GET /projects/{id}/observations/{oid}/url` (signed URL to the original)
- `GET /projects/{id}/versions`

## Resumable upload

1. `POST /uploads` with `{captureSessionId, filename, contentType, totalBytes}` returns `{id, chunkBytes, receivedParts}`.
2. `PUT /uploads/{id}/parts/{n}` sends the raw bytes of part n (1-based). Every part except the last must be exactly `chunkBytes` long. Parts may be retried.
3. `GET /uploads/{id}` returns `receivedParts`; use it to resume after an interruption.
4. `POST /uploads/{id}/complete` assembles the file, then:
   - checks magic bytes against the declared type;
   - probes videos with ffprobe and images with Pillow;
   - stores the original with its SHA-256;
   - returns the `Observation`.

`packages/shared/src/upload.ts:resumableUpload` implements the client side for web (Blob slices) and mobile (file byte ranges).

## Reconstruction jobs

| Endpoint | Purpose |
|---|---|
| `POST /projects/{id}/plan` | `{captureSessionIds, objective}` returns `{mode, model, reasons, alternatives, blocked}` |
| `POST /projects/{id}/reconstructions` | `{mode, profile, objective, captureSessionIds\|observationIds, options, idempotencyKey}`; returns 202 with `JobOut`. Returns 409 if the mode is blocked here and 429 over the concurrency limit. |
| `POST /projects/{id}/refine` | progressive refinement against the latest version |
| `GET /reconstructions/{jid}` | status, current stage, progress (`null` = indeterminate), per-stage runtime and peak RSS, actionable error |
| `POST /reconstructions/{jid}/cancel`, `POST /reconstructions/{jid}/retry` | retry resumes from checkpoints |
| `GET /reconstructions/{jid}/events?after=<id>` | Server-Sent Events (`stage`, `progress`, `log`, `artifact`, `status`, final `end`); replays events after `after` |
| `GET /reconstructions/{jid}/artifacts?kind=` | artifact records with signed `url` |
| `GET /reconstructions/{jid}/files/{path}` | JSON artifacts inline; other files as `{url}` |
| `GET /reconstructions/{jid}/metrics` | `isProxy` marks proxy metrics such as GIY |
| `POST /reconstructions/{jid}/exports` | `{format: stl\|3mf\|obj\|ply\|glb\|gltf, variant?, scaleToMm?, calibrated, bustPlane?, baseThickness, hollowWallThickness?, decimateTo?}` returns `{url, report}` with a printability report |
| `GET /reconstructions/{jid}/archive` | `.yor` archive (manifest + SHA-256 checksums) |

`options` accepts any config override, for example:

```json
{"video": {"strategy": "interval", "intervalMs": 33.333},
 "fiducials": {"enabled": true, "markerSizeMm": 30},
 "anomaly": {"rejection": "hard"},
 "selection": {"mode": "uniform", "maxCount": 40}}
```

## System and research

- `GET /health`, `GET /health/dependencies` (database, storage, redis, ffmpeg, CUDA, Python modules)
- `GET /models` (registry with availability), `GET /profiles`
- `GET /files/{key}?expires&signature`: HMAC-signed local-storage download
- `GET|POST /experiments`: `config` has the same format as `configs/experiments/*.yaml`. `dataset.path` and `reference` must resolve inside `YOR_DATASETSROOT`.
