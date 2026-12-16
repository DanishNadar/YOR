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

## Web on Vercel

`apps/web/vercel.json` holds the framework, install and build commands, so the only dashboard settings are:

- Root Directory: `apps/web` (keep "Include files outside the root directory" on; the build reads `packages/shared`).
- Environment variable: `NEXT_PUBLIC_API_URL=https://<your api>`. It is baked in at build time, so redeploy after changing it. Without it a production build has no API URL; the login page then asks for one. Users can override the URL on the login page or in Settings (stored per browser).
- Add the Vercel origin (for example `https://yor.vercel.app`) to `YOR_CORSORIGINS` on the API.

The backend cannot run on Vercel because jobs take minutes to hours and need GPUs and disk. Host it with Compose, Kubernetes or a VM.

Project settings that must stay as they are (both were wrong once and broke the build): Framework Preset **Next.js** (not FastAPI) and **Include files outside the root directory: on**.

### Serving the API from this machine

`scripts/serve_public.ps1` runs the API (SQLite, in-process worker, installed models) behind a Cloudflare quick tunnel, sets `NEXT_PUBLIC_API_URL` on the Vercel project to the tunnel URL and starts a production rebuild.

```powershell
winget install --id Cloudflare.cloudflared -e      # once
vercel login                                        # once; the repo root must be linked (vercel link --project yor)
powershell -ExecutionPolicy Bypass -File scripts\serve_public.ps1
```

- `services/api/.env` (git-ignored) must set `YOR_JWTSECRET`. The script sets `YOR_PUBLICBASEURL` and `YOR_CORSORIGINS` itself.
- The quick-tunnel URL changes on every start, so each start triggers a rebuild (about 30 s). The login page's API server field also accepts the new URL without waiting for the rebuild.
- The API is reachable from the internet while the script runs, and `YOR_ALLOWREGISTRATION=true` lets anyone register and queue jobs on this machine. Set it to `false` in `services/api/.env` once your account exists.
- For a URL that does not change, use a named Cloudflare tunnel on your own domain, or host the backend with Compose on a VM.

## Security checklist

- Set a random `YOR_JWTSECRET` of at least 32 bytes.
- Use HTTPS in front of the API and web (reverse proxy).
- Restrict `CORSORIGINS`.
- Keep `ALLOWREGISTRATION=false` for private deployments.
- Use S3 bucket policies with no public access; downloads use presigned URLs only.
- OpenMVS is AGPL. If you enable it on a network service, you must meet AGPL obligations.
