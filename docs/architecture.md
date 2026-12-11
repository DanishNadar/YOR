# Architecture

```
apps/web (Next.js 16, R3F)  ─┐                    ┌─ services/workers (Celery) ─┐
apps/mobile (Expo Router)   ─┼─ packages/shared ──┤                             ├─ yor (Python core)
                             │  typed client,     └─ services/api (FastAPI) ────┘     pipeline / reconstruction /
                             │  resumable upload,      SQLAlchemy ─ Postgres|SQLite   fusion / anomaly / selection /
                             │  SSE parser             storage ─ S3|MinIO|local       fiducials / evaluation / models
                             └────────────────────────────────────────────────────────
```

## Python core (`yor/`)

| Package | Responsibility |
|---|---|
| `core` | `GeometryBundle` with provenance and uncertainty, cameras and alignment, `.yor` archives |
| `anomaly` | image quality, feature table, detectors, regional analysis, weights, GRU temporal model and its training |
| `selection` | keyframe utility, GIY proxy |
| `fusion` | weighted / information / CI fusion, TSDF, adaptive evidence–prior objective, joint objective, completion |
| `fiducials` | AprilTag boards, detection, metric scale |
| `reconstruction` | video sampling, SfM (pycolmap), CPU dense stereo, dynamic, export, fabrication |
| `models` | registry with pinned revisions and licenses; adapters for TripoSR, MoGe-2, MediaPipe, COLMAP, OpenMVS, VGGT, MonST3R, InstantMesh |
| `pipeline` | `JobContext` (stages, checkpoints, progress, cancellation, artifacts, memory sampling), profiles and objectives, planner, mode runners, progressive refinement |
| `evaluation` | metrics, corruptions, experiment runner |
| `cli.py` | `yor` command |

## Job lifecycle

1. The client creates a project and a capture session, then uploads files in chunks (`/uploads`, resumable; the server sniffs magic bytes and probes videos with ffprobe). Each completed upload becomes an immutable `Observation`, stored with its SHA-256.
2. `POST /projects/{id}/reconstructions` resolves the mode (`auto` → planner), checks model availability, resolves profile + objective + overrides into a config snapshot, and enqueues the job. It enforces idempotency keys and per-user concurrency limits.
3. The worker (Celery, or the in-process executor) runs `executeJob`:
   - it materialises the observations into `workRoot/<job>/inputs`;
   - it runs `runPipeline` with a `JobContext`;
   - each stage writes `checkpoints/<stage>.json`, so retries skip completed stages;
   - progress, log, stage and artifact events go to `JobEvent` rows, which feed SSE.
4. On completion, artifacts are uploaded to storage and registered. Metrics are recorded and a new `ProjectVersion` is created.
5. Crashed workers are recovered through `requeueStaleJobs` (stale heartbeat), with Celery `acks_late` and `reject_on_worker_lost`.

## Multi-view stage order

validation → preprocessing → anomaly → keyframe-selection → [semantics (face)] → camera-poses → geometric-anomaly → fiducials → regional-reliability → reconstruction (dense + TSDF) → information-yield → [bust (face)] → mesh-optimization → completion → mesh-validation → export → [progressive-fusion]

## Storage layout

`users/<user>/projects/<project>/observations/<sha>/<file>` holds originals, which are never modified.

`users/<user>/projects/<project>/jobs/<job>/<relative artifact path>` holds artifacts.

The job work directory (`YOR_WORKROOT`) keeps intermediates for exports and archives. The API and the workers must share it.

## Frontends

- **Web.** TanStack Query handles data. The studio streams SSE through `fetch`, because the request needs an Authorization header. Large artifacts load through HMAC-signed URLs (local storage) or presigned S3 URLs.
- **Mobile.**
  - Tokens are kept in SecureStore.
  - Offline drafts are copied into the app's document directory.
  - Uploads read byte ranges from disk through `FileHandle`, so large videos never sit in JS memory.
  - Job status is polled, because React Native fetch cannot stream.
