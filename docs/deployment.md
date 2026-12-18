# Deployment

## Settings

All backend settings are environment variables with the `YOR_` prefix. Each name is the field name in `services/api/app/settings.py`, upper-cased, with no added underscores (for example `YOR_DATABASEURL`, `YOR_WORKROOT`, `YOR_JWTSECRET`).

| Variable | Default | Production |
|---|---|---|
| `DATABASEURL` | SQLite `data/yor.db` | `postgresql+psycopg://…` |
| `JWTSECRET` | dev value | **required**: the API refuses to start against Postgres with the default |
| `TASKBACKEND` | `inline` (thread in the API process) | `celery` |
| `REDISURL` | `redis://localhost:6379/0` | broker and result backend |
| `STORAGEBACKEND` | `local` (`STORAGEROOT`) | `s3` with `S3ENDPOINT`, `S3BUCKET`, `S3ACCESSKEY`, `S3SECRETKEY` |
| `WORKROOT` | `data/jobs` | a volume shared by the API and the workers |
| `DATASETSROOT` | `data/datasets` | where research experiments may read data |
| `PUBLICBASEURL` | `http://localhost:8000` | the API's public URL (used in signed local URLs) |
| `CORSORIGINS` | localhost web and Expo | your web origin(s) |
| `MAXUPLOADBYTES` | 20 GiB | |
| `UPLOADCHUNKBYTES` | 8 MiB | |
| `MAXCONCURRENTJOBSPERUSER` | 2 | |
| `RATELIMITPERMINUTE` | 600 | |
| `ALLOWREGISTRATION` | true | |

`YOR_ALLOW_NONCOMMERCIAL=1` enables VGGT and MonST3R. Use it for research deployments only.

## Docker Compose

```bash
cp .env.example .env     # fill in secrets
docker compose up --build
```

- The services are postgres, redis, minio (plus bucket init), api (runs `alembic upgrade head` on start), worker (CPU) and web.
- The GPU worker is `docker compose --profile gpu up worker-gpu`. It needs the NVIDIA Container Toolkit. Stop the CPU worker if every job should go to the GPU.
- `./.models` and `./third_party` are mounted read-write. Run `scripts/install_models.py` on the host first, or exec it inside the api container.

This setup was **not run on the build machine** (no Docker). Treat the first start as a smoke test.

## Database migrations

```bash
cd services/api
alembic upgrade head            # apply
alembic revision --autogenerate -m "describe change"   # after editing app/models.py
alembic check                   # CI: models and migrations agree
```

## Vercel (web, API and worker)

The live deployment runs entirely on Vercel (Hobby):

| Piece | Vercel project / resource | Root |
|---|---|---|
| Web app | `yor` (https://yor-reconstruction.vercel.app; `yor-silk.vercel.app` redirects there) | `apps/web` |
| API (FastAPI, Python 3.12 Function) | `yor-api` (https://yor-api.vercel.app) | `services/api` |
| Database | Neon Postgres (Marketplace) | |
| Object storage | Neon S3-compatible store (`AWS_*` vars from the integration) | |
| Reconstruction and export worker | Vercel Sandbox, booted from a prebuilt snapshot | |

Pushing to `main` redeploys both projects. Nothing runs on your machine.

### Web project

`apps/web/vercel.json` holds the framework, install and build commands. Dashboard settings that must stay as they are (both were wrong once and broke the build): Framework Preset **Next.js** and **Include files outside the root directory: on**. `NEXT_PUBLIC_API_URL=https://yor-api.vercel.app` is baked in at build time, so redeploy after changing it. It is the **Hosted** server choice; users pick **My own server** on the sign-in page or in Settings to use a server they run (see [local-server.md](local-server.md)). Never point this variable at a laptop or tunnel: the site breaks as soon as that machine stops.

### API project

`services/api` is a uv project (`pyproject.toml`, `uv.lock`, `.python-version`). `index.py` exposes `app.main:app`. Variables:

- From the Neon integration: `DATABASE_URL`, `AWS_ENDPOINT_URL_S3`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`. Settings read these names directly, and `postgres://` URLs get the psycopg driver.
- `YOR_JWTSECRET`, `YOR_CORSORIGINS=https://yor-reconstruction.vercel.app,https://yor-silk.vercel.app`, `YOR_STORAGEBACKEND=s3`, `YOR_TASKBACKEND=sandbox`, `YOR_WORKROOT` (a path under `/tmp`, the only writable disk in a Function).
- `YOR_MAXUPLOADBYTES=471859200` (450 MiB). `complete` copies each upload to the Function's `/tmp` (500 MB) to hash it and probe it, so larger files are refused when the upload starts.
- `YOR_SANDBOXSNAPSHOTID` and `YOR_WORKERCAPABILITIES`: both come from the snapshot build below.

Run migrations against Neon from your machine with `DATABASE_URL` pulled by `vercel env pull`, then `alembic upgrade head`.

How it works:

- **Uploads** go straight from the browser to storage: presigned part URL, PUT, confirm, complete. They never pass through the 4.5 MB Function body limit.
- **Jobs**: the Function starts a non-persistent Sandbox (4 vCPU / 8 GB) from the snapshot, copies in the deployed `app` and `yor` code, and runs `executeJob` detached. The worker writes events and results to Postgres, uploads artifacts, meshes and the `.yor` archive to storage, then powers off. Jobs that never report back are failed after `sandboxMinutes + 3` minutes.
- **Exports** (scale, hollow, printability) need open3d, which does not fit in the Function, so each export also runs in a short-lived Sandbox.
- **Experiments** are not available on the sandbox backend (503).

### Rebuilding the worker snapshot

Rebuild after changing Python dependencies, models or system packages (code changes do not need a rebuild; each job ships the deployed code):

```bash
cd services/api && vercel env pull      # refreshes VERCEL_OIDC_TOKEN
cd ../.. && PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/build_worker_snapshot.py
```

The script installs apt libraries and ffmpeg, a Python 3.12 venv with CPU torch, `yor[geometry,face,ml,api]` and the models. It smoke-tests TripoSR and MoGe-2, probes capabilities and writes `runs/worker-snapshot.json`. Then:

1. Set `YOR_SANDBOXSNAPSHOTID` and `YOR_WORKERCAPABILITIES` (the compact JSON of `capabilities`) on `yor-api` with `vercel env add NAME production --value ... --force --yes`. In Git Bash, prefix the command with `MSYS_NO_PATHCONV=1`.
2. Redeploy `yor-api`.
3. Delete the previous snapshot. A snapshot is about 5.8 GB and Hobby allows 15 GB.

### Hobby limits that apply

- Sandbox: 45-minute sessions and about 5 hours of active CPU a month. When the allowance runs out, jobs fail with an actionable message until it resets.
- Workers are CPU-only, so GPU-only models are listed as blocked.
- Functions: 300 s per request. That is enough for upload completion of files up to the cap above.

### Serving the API from your own computer (optional)

`scripts/serve_local.ps1` runs the API on your machine, optionally behind a Cloudflare quick tunnel (`-Public`). It never changes the Vercel projects; users select it on the sign-in page. Setup, running and use are in [local-server.md](local-server.md).

## Security checklist

- Set a random `YOR_JWTSECRET` of at least 32 bytes.
- Use HTTPS in front of the API and web (reverse proxy).
- Restrict `CORSORIGINS`.
- Keep `ALLOWREGISTRATION=false` for private deployments.
- Use S3 bucket policies with no public access; downloads use presigned URLs only.
- OpenMVS is AGPL. If you enable it on a network service, you must meet AGPL obligations.
