import os
import sys
import time
from pathlib import Path

import pytest

repoRoot = Path(__file__).resolve().parents[2]
datasetDir = repoRoot / "data" / "datasets" / "SceauxCastle" / "images"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("api")
    os.environ.update({
        "YOR_DATABASEURL": f"sqlite:///{(root / 'test.db').as_posix()}", "YOR_STORAGEROOT": str(root / "storage"),
        "YOR_WORKROOT": str(root / "jobs"), "YOR_TASKBACKEND": "inline", "YOR_UPLOADCHUNKBYTES": str(256 * 1024),
        "YOR_PUBLICBASEURL": "http://testserver", "YOR_MAXCONCURRENTJOBSPERUSER": "5",
    })
    sys.path.insert(0, str(repoRoot / "services" / "api"))
    for name in [m for m in sys.modules if m == "app" or m.startswith("app.")]:
        del sys.modules[name]
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as testClient:
        yield testClient


def register(client, email):
    response = client.post("/auth/register", json={"email": email, "password": "correct horse battery"})
    assert response.status_code == 201, response.text
    return {"Authorization": f"Bearer {response.json()['accessToken']}"}


def uploadFile(client, headers, captureId, path, contentType, skipThenResume=False):
    data = path.read_bytes()
    created = client.post("/uploads", headers=headers, json={"captureSessionId": captureId, "filename": path.name, "contentType": contentType, "totalBytes": len(data)}).json()
    chunk = created["chunkBytes"]
    parts = list(range(1, -(-len(data) // chunk) + 1))
    if skipThenResume and len(parts) > 1:
        # Simulate an interrupted upload: send all but one part, query state, then send the rest
        for part in parts[:-1]:
            client.put(f"/uploads/{created['id']}/parts/{part}", headers=headers, content=data[(part - 1) * chunk:part * chunk])
        incomplete = client.post(f"/uploads/{created['id']}/complete", headers=headers)
        assert incomplete.status_code == 409
        state = client.get(f"/uploads/{created['id']}", headers=headers).json()
        parts = [p for p in parts if p not in state["receivedParts"]]
    for part in parts:
        response = client.put(f"/uploads/{created['id']}/parts/{part}", headers=headers, content=data[(part - 1) * chunk:part * chunk])
        assert response.status_code == 200, response.text
    completed = client.post(f"/uploads/{created['id']}/complete", headers=headers)
    assert completed.status_code == 200, completed.text
    return completed.json()


def waitForJob(client, headers, jobId, timeout=900):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/reconstructions/{jobId}", headers=headers).json()
        if job["status"] in ("completed", "failed", "cancelled"):
            return job
        time.sleep(1.0)
    raise TimeoutError(jobId)


def test_auth_and_ownership(client):
    alice = register(client, "alice@example.com")
    bob = register(client, "bob@example.com")
    project = client.post("/projects", headers=alice, json={"name": "castle"}).json()
    assert client.get(f"/projects/{project['id']}", headers=bob).status_code == 404
    assert client.get(f"/projects/{project['id']}", headers={}).status_code == 401
    assert client.get("/projects", headers=bob).json() == []


def test_upload_validation_rejects_mismatched_content(client, tmp_path):
    headers = register(client, "carol@example.com")
    project = client.post("/projects", headers=headers, json={"name": "x"}).json()
    capture = client.post(f"/projects/{project['id']}/captures", headers=headers, json={}).json()
    fake = tmp_path / "fake.jpg"
    fake.write_bytes(b"MZ" + b"\x00" * 1000)
    created = client.post("/uploads", headers=headers, json={"captureSessionId": capture["id"], "filename": "../../fake.jpg", "contentType": "image/jpeg", "totalBytes": 1002}).json()
    assert created["filename"] == "fake.jpg"
    client.put(f"/uploads/{created['id']}/parts/1", headers=headers, content=fake.read_bytes())
    assert client.post(f"/uploads/{created['id']}/complete", headers=headers).status_code == 415
    assert client.post("/uploads", headers=headers, json={"captureSessionId": capture["id"], "filename": "a.exe", "contentType": "application/x-msdownload", "totalBytes": 10}).status_code == 415


@pytest.mark.integration
@pytest.mark.skipif(not datasetDir.exists(), reason="SceauxCastle dataset not downloaded (scripts/download_test_data.py)")
def test_multi_image_end_to_end(client):
    headers = register(client, "dana@example.com")
    project = client.post("/projects", headers=headers, json={"name": "sceaux", "subjectType": "scene"}).json()
    capture = client.post(f"/projects/{project['id']}/captures", headers=headers, json={"kind": "images"}).json()
    images = sorted(datasetDir.glob("*.JPG"))[:6]
    observations = [uploadFile(client, headers, capture["id"], path, "image/jpeg", skipThenResume=(i == 0)) for i, path in enumerate(images)]
    assert all(o["width"] > 0 for o in observations)
    plan = client.post(f"/projects/{project['id']}/plan", headers=headers, json={"captureSessionIds": [capture["id"]]}).json()
    assert plan["mode"] == "multi-image"
    job = client.post(f"/projects/{project['id']}/reconstructions", headers=headers, json={"mode": "multi-image", "profile": "fast", "objective": "visual", "captureSessionIds": [capture["id"]], "idempotencyKey": "k1"}).json()
    duplicate = client.post(f"/projects/{project['id']}/reconstructions", headers=headers, json={"mode": "multi-image", "profile": "fast", "captureSessionIds": [capture["id"]], "idempotencyKey": "k1"}).json()
    assert duplicate["id"] == job["id"]
    finished = waitForJob(client, headers, job["id"])
    assert finished["status"] == "completed", finished["error"]
    stageNames = {s["name"] for s in finished["stages"]}
    assert {"anomaly", "keyframe-selection", "camera-poses", "reconstruction", "export"} <= stageNames
    artifacts = client.get(f"/reconstructions/{job['id']}/artifacts", headers=headers).json()
    glb = next(a for a in artifacts if a["kind"] == "mesh" and a["relativePath"].endswith(".glb"))
    download = client.get(glb["url"].replace("http://testserver", ""))
    assert download.status_code == 200 and download.content[:4] == b"glTF"
    tampered = glb["url"].replace("signature=", "signature=0")
    assert client.get(tampered.replace("http://testserver", "")).status_code == 403
    metrics = {m["name"]: m for m in client.get(f"/reconstructions/{job['id']}/metrics", headers=headers).json()}
    assert metrics["giyProxy"]["isProxy"] is True
    assert metrics["meanReprojectionError"]["value"] < 2.0
    export = client.post(f"/reconstructions/{job['id']}/exports", headers=headers, json={"format": "stl", "scaleToMm": 1000.0, "calibrated": False}).json()
    assert export["report"]["printReady"] is False
    assert any("not calibrated" in issue for issue in export["report"]["issues"])
    versions = client.get(f"/projects/{project['id']}/versions", headers=headers).json()
    assert versions[0]["number"] == 1
    events = client.get(f"/reconstructions/{job['id']}/events", headers=headers)
    assert "event: stage" in events.text and "event: end" in events.text


def test_cancel_queued_job(client, tmp_path):
    import cv2
    import numpy as np

    headers = register(client, "erin@example.com")
    project = client.post("/projects", headers=headers, json={"name": "cancel"}).json()
    capture = client.post(f"/projects/{project['id']}/captures", headers=headers, json={}).json()
    image = tmp_path / "noise.png"
    cv2.imwrite(str(image), (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8))
    uploadFile(client, headers, capture["id"], image, "image/png")
    uploadFile(client, headers, capture["id"], image, "image/png")
    job = client.post(f"/projects/{project['id']}/reconstructions", headers=headers, json={"mode": "multi-image", "profile": "fast", "captureSessionIds": [capture["id"]]}).json()
    cancelled = client.post(f"/reconstructions/{job['id']}/cancel", headers=headers)
    assert cancelled.status_code in (200, 409)
    final = waitForJob(client, headers, job["id"], timeout=300)
    assert final["status"] in ("cancelled", "failed")


def test_account_deletion(client):
    headers = register(client, "frank@example.com")
    client.post("/projects", headers=headers, json={"name": "gone"})
    assert client.delete("/auth/me", headers=headers).status_code == 204
    assert client.get("/projects", headers=headers).status_code == 401
