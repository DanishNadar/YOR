# YOR: notes for coding agents

## Layout
- `yor/`: Python core and CLI (`yor ...`)
  - `pipeline/`: modes, stages, checkpoints
  - `models/adapters/`: one adapter per pretrained model
  - `fusion/`, `anomaly/`, `selection/`, `fiducials/`, `evaluation/`
- `services/api/`: FastAPI app (`app/`), Alembic migrations (`migrations/`), Celery worker (`app/celeryApp.py`)
- `packages/shared/`: TypeScript API client; types generated from `services/api/openapi.json`
- `apps/web/`: Next.js 16 + R3F studio
- `apps/mobile/`: Expo SDK 58 / Expo Router
- `configs/experiments/`: benchmark and ablation YAML
- `scripts/`: model install, test data, synthetic renders
- `third_party/`: pinned upstream model sources (not edited)

## Rules that matter here
- **No simulated output.** Never add placeholder geometry, fake progress, made-up metrics or controls that do nothing. If a model or binary is missing, raise a clear error and list the mode as blocked.
- **Every vertex keeps its provenance.** Do not merge `GENERATIVE` / `INTERPOLATED` geometry into measured geometry without its label. Original uploads and intermediate artifacts are never overwritten.
- **GIY is a proxy, not entropy.** Keep `isProxy: true` and the wording everywhere.
- **Face privacy.**
  - No external calls with face images.
  - No identity recognition.
  - No training on user data without the consent flag.
- **Status claims must be earned.** Update `IMPLEMENTATION_STATUS.md` only with evidence from a real run.

## Style (user preference)
- No docstrings or multi-line comment blocks. Use one-line `#` comments, only where they add meaning.
- camelCase for variables, functions and JSON fields; PascalCase for classes.
- No new dependencies or abstractions without a concrete need.

## Commands
```bash
.venv/Scripts/python.exe -m pytest -q                 # unit + API + video integration (excludes model tests)
.venv/Scripts/python.exe -m pytest -q -m model        # real-model smoke tests (needs scripts/install_models.py)
cd services/api && alembic upgrade head && alembic check
cd apps/web && npx tsc --noEmit && npx next build
cd apps/mobile && npx tsc --noEmit && npx expo-doctor
```

## Gotchas
- **Settings env vars** use the field name with no extra underscores: `YOR_DATABASEURL`, `YOR_WORKROOT`, `YOR_JWTSECRET`, `YOR_DATASETSROOT`.
- **After changing API schemas**, regenerate `services/api/openapi.json` from `app.main:app.openapi()`, then run `npm run generate` in `packages/shared`.
- **GLB custom attributes** are read back lowercased by three.js (`_provenance`, `_confidence`, `_observationcount`).
- **Keyframe names** are `v<video>_frame_<sampleIndex>_<timestamp>ms.jpg`. The index is the *sample* index, so match by timestamp.
- **Pipeline stages resume from checkpoints.** Rerunning a benchmark reuses them, so delete the run directory for cold timings.
- **On Windows Git Bash**, prefix commands that take `/route` arguments with `MSYS_NO_PATHCONV=1`.
