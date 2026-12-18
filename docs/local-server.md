# Running the YOR server on your own computer

YOR works without this. The site at https://yor-reconstruction.vercel.app uses the hosted API (`https://yor-api.vercel.app`) by default, and nothing has to run on your machine.

Run your own server when you want:

- **More compute than the hosted plan allows.** Hosted jobs are CPU-only, must finish in 45 minutes, and share about 5 hours of compute a month. A local server has no time limit and uses your GPU if you have one.
- **Models the hosted worker does not have.** Examples are CUDA-only models and research-licensed models enabled with `YOR_ALLOW_NONCOMMERCIAL=1`.
- **To keep uploads on your own disk.** Photos, video and results stay in `data/` on your computer.

The hosted server and your own server are separate. Each has its own accounts and projects, so register once on each.

## One-time setup

You need:

- Windows, macOS or Linux.
- Python 3.10–3.12 and Git.
- ffmpeg and ffprobe on `PATH`. On Windows: `winget install --id Gyan.FFmpeg -e`.

Run these from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\activate                       # macOS/Linux: source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision   # CPU
# NVIDIA GPU instead: pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision
pip install -e ".[geometry,face,ml,api]"
python scripts/install_models.py             # commercially usable CPU models; add ids to install more
python scripts/install_models.py --list      # shows what is installed and what is blocked, and why
```

The models take several GB in `.models/`. You only need to install them once.

You can also install `cloudflared`. You only need it to reach your server from another device over the internet (`-Public` below). On Windows: `winget install --id Cloudflare.cloudflared -e`.

Face portraits use rule-based face classes (hair, skin, clothing, eyes, brows, lips, glasses) built from MediaPipe landmarks and the photo's own colours. A more detailed face-parsing model can be installed (`python scripts/install_models.py face-parsing`), but its licence allows research use only. It runs only if `YOR_ALLOW_NONCOMMERCIAL=1` is set in `services/api/.env`.

## Starting the server

On Windows, run this from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\serve_local.ps1
```

The script:

1. Creates `services/api/.env` with a private signing key on the first run (`YOR_JWTSECRET`). This file is gitignored.
2. Brings the local database (`data/yor.db`) up to date.
3. Starts the API on `http://localhost:8000`.
4. Prints the URL to enter in the site.

Leave the window open while you use YOR. Press **Ctrl+C** to stop. Jobs that are still running are picked up again the next time the server starts.

Choose a mode:

| You want to use YOR from… | Command | URL to enter |
|---|---|---|
| A browser on the same computer | `scripts\serve_local.ps1` | `http://localhost:8000` |
| Any device over the internet | `scripts\serve_local.ps1 -Public` | the `https://….trycloudflare.com` URL it prints |
| The YOR mobile app on the same Wi-Fi | `scripts\serve_local.ps1 -Lan` | `http://<your computer's IP>:8000` (printed) |

Notes:

- **The `-Public` URL changes every time you start the script**, so enter the new one each time. Anyone who has it can reach your server's login page, so keep `YOR_ALLOWREGISTRATION=false` in `services/api/.env` once you have made your account.
- **`-Lan` is only for the mobile app and local development.** The hosted site is served over HTTPS, and browsers block an HTTPS page from calling a plain `http://192.168…` address. Use `-Public` for other browsers.
- **The port is configurable.** Add `-Port 8010` if 8000 is taken.

### On macOS or Linux

```bash
cd services/api
alembic upgrade head
YOR_CORSORIGINS=https://yor-reconstruction.vercel.app,http://localhost:3000 uvicorn app.main:app --port 8000
```

`services/api/.env` must set `YOR_JWTSECRET`. To make one:

```bash
python -c "import secrets;print(secrets.token_urlsafe(48))"
```

## Using it from the site

1. Open https://yor-reconstruction.vercel.app.
2. On the sign-in page, under **Server**, choose **My own server** and enter the URL the script printed.
3. The first time, click **Create an account**. This account lives only on your server.
4. Use YOR as usual. Uploads, jobs and results run on your computer.

To go back, sign out and choose **Hosted**. You can also switch later under **Settings → Server**. The browser remembers your last choice.

Chrome may ask whether the site may **access devices on your local network**. Allow it, or Chrome blocks the site from reaching `localhost`.

## Where things are stored

| What | Where |
|---|---|
| Accounts, projects, jobs | `data/yor.db` (SQLite) |
| Uploaded originals and exported files | `data/storage/` |
| Job working directories, meshes, checkpoints | `data/jobs/` |
| Models | `.models/` |

All of these are gitignored. To start over with an empty server, stop it and delete `data/`. Back up `data/` if you want to keep your projects.

## Checking that it works

- **Is the server up?** Open `http://localhost:8000/health`. It should return `{"status":"ok"}`.
- **Which models can run?** `http://localhost:8000/health/dependencies` lists the models and binaries this machine can run, and why any are blocked.
- **Interactive API reference:** `http://localhost:8000/docs`.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| "Could not reach the YOR API at …" | The server is not running, the URL is wrong, or it is an old `-Public` URL. Restart the script and enter the URL it prints. Check `/health` in the same browser. |
| The same message, but `/health` opens fine | The site's origin is not allowed. The script allows `yor-reconstruction.vercel.app` and `yor-silk.vercel.app`; for another address, pass `-WebOrigins "https://your-site"`. |
| `table models already exists` | Fixed in the script, which marks an API-created database as migrated. To fix it by hand: `cd services/api; alembic stamp head`. |
| A mode is listed as blocked | Its model or binary is missing. Run `python scripts/install_models.py <id>`, or see the reason at `/health/dependencies`. |
| Port 8000 already in use | Another server is running. Stop it, or use `-Port 8010` and enter that URL. |
| The hosted site stopped working after an old script | Older versions of the script repointed the live site at the tunnel. That no longer happens. The site always defaults to the hosted API, and choosing **Hosted** on the sign-in page restores it. |

Deployment of the hosted API itself is described in [deployment.md](deployment.md).
