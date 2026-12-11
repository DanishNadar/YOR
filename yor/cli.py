from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(add_completion=False, help="YOR research command line")


def collectInputs(inputs: list[Path]) -> list[Path]:
    from yor.pipeline.planner import imageExtensions, videoExtensions

    files: list[Path] = []
    for item in inputs:
        if item.is_dir():
            files += sorted(p for p in item.iterdir() if p.suffix.lower() in imageExtensions | videoExtensions)
        else:
            files.append(item)
    return files


def printEvent(event: dict) -> None:
    if event["type"] == "stage":
        typer.echo(f"[{event['stage']}] {event['status']}" + (f" ({event['runtimeSeconds']:.1f}s)" if event.get("runtimeSeconds") else ""))
    elif event["type"] == "progress" and event.get("message"):
        progress = "..." if event["progress"] is None else f"{event['progress']:.0%}"
        typer.echo(f"  {event['stage']} {progress} {event['message']}", err=True)


@app.command()
def reconstruct(
    input: list[Path] = typer.Option(..., "--input", "-i", help="image(s), video(s) or a directory"),
    mode: str = typer.Option("auto", help="auto|single-view|scene|multi-image|video|face|dynamic"),
    profile: str = typer.Option("balanced", help="fast|balanced|high-fidelity|research"),
    objective: str = typer.Option("visual", help="fabrication|visual|spatial|dynamic|research"),
    model: Optional[str] = typer.Option(None, help="model override, e.g. triposr"),
    frameIntervalMs: Optional[float] = typer.Option(None, "--frame-interval-ms"),
    sampling: Optional[str] = typer.Option(None, help="interval|native|adaptive"),
    markerSizeMm: Optional[float] = typer.Option(None, "--marker-size-mm", help="AprilTag edge length for metric scale"),
    config: Optional[Path] = typer.Option(None, help="YAML overrides"),
    output: Path = typer.Option(Path("runs"), "--output", "-o"),
    jobId: Optional[str] = typer.Option(None, "--job-id", help="reuse an id to resume from checkpoints"),
) -> None:
    from yor.pipeline.context import JobContext
    from yor.pipeline.modes import runPipeline
    from yor.pipeline.planner import recommend, summarizeInputs
    from yor.pipeline.profiles import resolveConfig

    files = collectInputs(input)
    if mode == "auto":
        recommendation = recommend(summarizeInputs(files, objective))
        typer.echo(f"auto mode -> {recommendation.mode}: " + "; ".join(recommendation.reasons))
        mode = recommendation.mode
    overrides: dict = {}
    if frameIntervalMs is not None:
        overrides.setdefault("video", {})["intervalMs"] = frameIntervalMs
    if sampling is not None:
        overrides.setdefault("video", {})["strategy"] = sampling
    if markerSizeMm is not None:
        overrides["fiducials"] = {"enabled": True, "markerSizeMm": markerSizeMm}
    if model is not None and mode == "scene":
        overrides["sceneModel"] = model
    elif model is not None and model != "triposr" and mode == "single-view":
        raise typer.BadParameter(f"model {model} is not available for single-view on this installation")
    resolved = resolveConfig(profile, objective, overrides, config)
    jobId = jobId or uuid.uuid4().hex[:12]
    context = JobContext(output / jobId, jobId, resolved, onEvent=printEvent)
    summary = runPipeline(mode, files, context)
    typer.echo(json.dumps({"jobId": jobId, "workDir": str(output / jobId), "wallSeconds": round(summary["wallSeconds"], 1)}, indent=2))


@app.command()
def plan(input: list[Path] = typer.Option(..., "--input", "-i"), objective: str = "visual") -> None:
    from yor.pipeline.planner import recommend, summarizeInputs

    typer.echo(json.dumps(recommend(summarizeInputs(collectInputs(input), objective)).asDict(), indent=2))


@app.command()
def models() -> None:
    from yor.models.registry import availability, modelSpecs

    for spec in modelSpecs.values():
        status = availability(spec)
        typer.echo(f"{spec.modelId:14} {spec.task:24} {spec.license:45} {'AVAILABLE' if status['available'] else 'BLOCKED: ' + '; '.join(status['blockedReasons'])}")


@app.command()
def markers(ids: str = typer.Option("0,1,2,3,4,5"), sizeMm: float = typer.Option(30.0, "--size-mm"), output: Path = typer.Option(Path("markers"))) -> None:
    from yor.fiducials.markers import saveBoard

    board = saveBoard(output, [int(i) for i in ids.split(",")], sizeMm)
    typer.echo(f"wrote {output}/fiducial_board.(png|pdf|json) with {len(board.markers)} markers of {sizeMm} mm")


@app.command()
def benchmark(config: Path = typer.Option(..., "--config")) -> None:
    from yor.evaluation.experiments import runExperiment

    typer.echo(json.dumps(runExperiment(config), indent=2, default=str))


@app.command()
def ablate(config: Path = typer.Option(..., "--config")) -> None:
    from yor.evaluation.experiments import runExperiment

    typer.echo(json.dumps(runExperiment(config), indent=2, default=str))


# Videos are sampled at 100 ms into frame folders under the output's directory; folders are used as-is
def frameFolder(source: Path, workDir: Path) -> Path:
    from yor.pipeline.planner import videoExtensions
    from yor.reconstruction.video import SamplingConfig, extractFrames

    if source.is_dir():
        return source
    if source.suffix.lower() not in videoExtensions:
        raise typer.BadParameter(f"{source} is neither a frame folder nor a video")
    import hashlib

    target = workDir / f"frames_{source.stem}_{hashlib.sha1(str(source.resolve()).encode()).hexdigest()[:8]}"
    if not target.exists():
        extractFrames(source, target, SamplingConfig(intervalMs=100.0, maxLongSide=640))
    return target


@app.command("train-temporal")
def trainTemporal(
    train: list[Path] = typer.Option(..., "--train", help="clean frame folders or videos used for training"),
    evaluate: Path = typer.Option(..., "--eval", help="held-out clean frame folder or video; corruptions are injected into it"),
    output: Path = typer.Option(Path("runs/temporal/gru.pt"), "--output"),
    corruptFraction: float = typer.Option(0.1, "--corrupt-fraction"),
    epochs: int = typer.Option(60),
    window: int = typer.Option(6),
    seed: int = typer.Option(0),
) -> None:
    from yor.anomaly.temporal import TemporalConfig
    from yor.anomaly.training import trainTemporalModel

    workDir = output.parent
    workDir.mkdir(parents=True, exist_ok=True)
    result = trainTemporalModel([frameFolder(p, workDir) for p in train], frameFolder(evaluate, workDir), output, corruptFraction, TemporalConfig(window=window, epochs=epochs, seed=seed), seed)
    result.pop("trainingHistory", None)
    typer.echo(json.dumps(result, indent=2, default=float))


@app.command("export-archive")
def exportArchive(workDir: Path, output: Path, projectId: str = "local") -> None:
    from yor.core.archive import writeArchive

    summaryPath = workDir / "metrics" / "job_summary.json"
    reproducibility = json.loads(summaryPath.read_text())["config"] if summaryPath.exists() else {}
    manifest = writeArchive(workDir, output, projectId, reproducibility=reproducibility)
    typer.echo(f"wrote {output} with {len(manifest.entries)} entries")


@app.command("import-archive")
def importArchive(archive: Path, destination: Path) -> None:
    from yor.core.archive import extractArchive

    manifest = extractArchive(archive, destination)
    typer.echo(f"validated and extracted {len(manifest.entries)} entries to {destination}")


if __name__ == "__main__":
    app()
