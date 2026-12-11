# Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `mode X is unavailable on this server` (409) | A required model is blocked. | Check `GET /models` or `yor models` for `blockedReasons`. Install with `scripts/install_models.py`, or enable non-commercial models with `YOR_ALLOW_NONCOMMERCIAL=1`. |
| `TSDF contains no zero crossing` | No dense view produced usable depth: textureless subject, too little parallax, or every frame weighted near zero. | Capture with more texture and parallax. Use `profile=balanced` for more keyframes. Check the anomaly weights in the studio. |
| Few images registered | Low overlap or repetitive texture. | Overlap consecutive views by about 70%. For video, use a shorter sampling interval. |
| `UnicodeEncodeError` on Windows consoles | cp1252 console encoding. | The CLI prints ASCII. Set `PYTHONIOENCODING=utf-8` for your own scripts. |
| `No onnxruntime backend found` (TripoSR) | rembg is installed without a backend. | `pip install "rembg[cpu]"` (or `rembg[gpu]`). |
| TripoSR state_dict key mismatch | Newer `transformers` renamed ViT keys. | Handled by `remapVitKeys`. Update `transformers` only together with the TripoSR smoke test. |
| OpenCV `stereoRectify` gemm assertion | OpenCV 5 needs explicit distortion and translation shapes. | Already handled in `dense.py`. Do not pass `None` distortion. |
| Web shows the login page after signing in | The API URL is unreachable or CORS blocks it. | Check `NEXT_PUBLIC_API_URL` (web) or Settings → API endpoint, and `YOR_CORSORIGINS`. |
| Studio viewer is empty while a job runs | Artifacts are registered when the job completes. | Watch the stage list and event log; the geometry appears on completion. |
| Mobile cannot reach the API | `localhost` on a device points at the device itself. | Use `10.0.2.2` (Android emulator) or the host's LAN IP. |
| Jobs stay `running` after an API restart | The inline executor died with the process. | On startup the API re-queues stale jobs (`requeueStaleJobs`), which resume from checkpoints. |
| Git Bash mangles `/path` arguments to Node scripts | MSYS path conversion. | `export MSYS_NO_PATHCONV=1`. |
| Settings via environment ignored | Wrong variable name. | Use field names without extra underscores, for example `YOR_DATABASEURL`, not `YOR_DATABASE_URL`. |
