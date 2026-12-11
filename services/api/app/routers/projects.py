from __future__ import annotations

import shutil

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import getDb
from app.models import CaptureSession, Observation, Project, ProjectVersion, User
from app.schemas import CaptureSessionCreate, CaptureSessionOut, ObservationOut, ProjectCreate, ProjectOut, ProjectUpdate, VersionOut
from app.security import currentUser, ownedProject
from app.settings import getSettings
from app.storage import getStorage

router = APIRouter(prefix="/projects", tags=["projects"])


@router.get("", response_model=list[ProjectOut])
def listProjects(db: Session = Depends(getDb), user: User = Depends(currentUser)) -> list[Project]:
    return list(db.scalars(select(Project).where(Project.ownerId == user.id).order_by(Project.updatedAt.desc())))


@router.post("", response_model=ProjectOut, status_code=201)
def createProject(body: ProjectCreate, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> Project:
    project = Project(ownerId=user.id, **body.model_dump())
    db.add(project)
    db.commit()
    return project


@router.get("/{projectId}", response_model=ProjectOut)
def getProject(projectId: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> Project:
    return ownedProject(projectId, user, db)


@router.patch("/{projectId}", response_model=ProjectOut)
def updateProject(projectId: str, body: ProjectUpdate, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> Project:
    project = ownedProject(projectId, user, db)
    for key, value in body.model_dump(exclude_none=True).items():
        setattr(project, key, value)
    db.commit()
    return project


@router.delete("/{projectId}", status_code=204)
def deleteProject(projectId: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> None:
    project = ownedProject(projectId, user, db)
    getStorage().delete(f"users/{user.id}/projects/{project.id}")
    for job in project.jobs:
        shutil.rmtree(getSettings().workRoot / job.id, ignore_errors=True)
    db.delete(project)
    db.commit()


@router.post("/{projectId}/captures", response_model=CaptureSessionOut, status_code=201)
def createCapture(projectId: str, body: CaptureSessionCreate, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> CaptureSession:
    project = ownedProject(projectId, user, db)
    capture = CaptureSession(projectId=project.id, **body.model_dump())
    db.add(capture)
    db.commit()
    return capture


@router.get("/{projectId}/captures", response_model=list[CaptureSessionOut])
def listCaptures(projectId: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> list[CaptureSession]:
    return ownedProject(projectId, user, db).captureSessions


@router.get("/{projectId}/observations", response_model=list[ObservationOut])
def listObservations(projectId: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> list[Observation]:
    project = ownedProject(projectId, user, db)
    return list(db.scalars(select(Observation).join(CaptureSession).where(CaptureSession.projectId == project.id).order_by(Observation.createdAt)))


@router.get("/{projectId}/observations/{observationId}/url")
def observationUrl(projectId: str, observationId: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> dict:
    project = ownedProject(projectId, user, db)
    observation = db.get(Observation, observationId)
    if observation is None or observation.captureSession.projectId != project.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "observation not found")
    return {"url": getStorage().signedUrl(observation.storageKey, observation.filename)}


@router.get("/{projectId}/versions", response_model=list[VersionOut])
def listVersions(projectId: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> list[ProjectVersion]:
    return ownedProject(projectId, user, db).versions
