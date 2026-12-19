from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from yor.core.representation import GeometryBundle, Units


@dataclass
class PrintabilityReport:
    vertices: int
    faces: int
    watertight: bool
    windingConsistent: bool
    edgeManifold: bool
    vertexManifold: bool
    selfIntersecting: bool | None
    boundaryEdges: int
    degenerateFaces: int
    duplicateFaces: int
    components: int
    volume: float | None
    surfaceArea: float
    boundingBox: list[float]
    units: str
    metricCalibrated: bool
    minWallThickness: float | None = None
    issues: list[str] = field(default_factory=list)

    @property
    def printReady(self) -> bool:
        return not self.issues

    def asDict(self) -> dict:
        return {**asdict(self), "printReady": self.printReady}


def toTrimesh(bundle: GeometryBundle):
    import trimesh

    return trimesh.Trimesh(bundle.positions, bundle.faces, vertex_colors=bundle.get("colors"), process=False)


def toOpen3d(bundle: GeometryBundle):
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(bundle.positions.astype(np.float64)), o3d.utility.Vector3iVector(bundle.faces.astype(np.int32)))
    colors = bundle.get("colors")
    if colors is not None:
        mesh.vertex_colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    return mesh


def fromTrimesh(mesh, template: GeometryBundle, metadataUpdate: dict | None = None) -> GeometryBundle:
    bundle = GeometryBundle(np.asarray(mesh.vertices), np.asarray(mesh.faces), coordinateFrame=template.coordinateFrame, units=template.units, metricCalibrated=template.metricCalibrated, scaleSource=template.scaleSource, modelRegistry=list(template.modelRegistry), metadata={**template.metadata, **(metadataUpdate or {})})
    bundle.setAttribute("normals", np.asarray(mesh.vertex_normals))
    if mesh.visual.kind == "vertex":
        bundle.setAttribute("colors", np.asarray(mesh.visual.vertex_colors)[:, :3])
    return bundle


# Carries per-vertex attributes (provenance, confidence…) onto a modified mesh by nearest original vertex
def transferAttributes(source: GeometryBundle, target: GeometryBundle, names: tuple[str, ...] = ("provenance", "confidence", "uncertainty", "observationCount", "reliefRatio")) -> GeometryBundle:
    from scipy.spatial import cKDTree

    _, nearest = cKDTree(source.positions).query(target.positions)
    for name in names:
        values = source.get(name)
        if values is not None:
            target.setAttribute(name, values[nearest])
    return target


def cleanMesh(bundle: GeometryBundle, keepLargestComponent: bool = True, minComponentFraction: float = 0.02) -> tuple[GeometryBundle, dict]:
    mesh = toTrimesh(bundle)
    before = {"vertices": len(mesh.vertices), "faces": len(mesh.faces)}
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    removedComponents = 0
    if keepLargestComponent and len(mesh.faces):
        parts = mesh.split(only_watertight=False)
        if len(parts) > 1:
            largest = max(len(p.faces) for p in parts)
            # Separate parts built on purpose (an eyeglasses frame and its temples) are small but kept
            protected = bundle.get("glassesFrame")
            protectedPoints = bundle.positions[protected.astype(bool)] if protected is not None and protected.any() else None
            if protectedPoints is not None:
                from scipy.spatial import cKDTree

                tree = cKDTree(protectedPoints)
            isProtected = lambda part: protectedPoints is not None and float(tree.query(part.vertices[:1])[0][0]) < 1e-6
            kept = [p for p in parts if len(p.faces) >= minComponentFraction * largest or isProtected(p)]
            removedComponents = len(parts) - len(kept)
            import trimesh

            mesh = trimesh.util.concatenate(kept)
    import trimesh

    trimesh.repair.fix_winding(mesh)
    trimesh.repair.fix_normals(mesh)
    result = transferAttributes(bundle, fromTrimesh(mesh, bundle))
    return result, {"before": before, "after": {"vertices": len(mesh.vertices), "faces": len(mesh.faces)}, "removedComponents": removedComponents}


def decimate(bundle: GeometryBundle, targetFaces: int) -> GeometryBundle:
    import trimesh

    if len(bundle.faces) <= targetFaces:
        return bundle
    mesh = toOpen3d(bundle).simplify_quadric_decimation(targetFaces)
    mesh.compute_vertex_normals()
    result = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles), vertex_colors=(np.asarray(mesh.vertex_colors) * 255).astype(np.uint8) if mesh.has_vertex_colors() else None, process=False)
    return transferAttributes(bundle, fromTrimesh(result, bundle, {"decimatedTo": targetFaces}))


# Taubin smoothing does not shrink the surface like plain Laplacian smoothing
def smooth(bundle: GeometryBundle, iterations: int = 5) -> GeometryBundle:
    import trimesh

    mesh = toTrimesh(bundle)
    trimesh.smoothing.filter_taubin(mesh, iterations=iterations)
    return transferAttributes(bundle, fromTrimesh(mesh, bundle, {"taubinIterations": iterations}))


# Watertight closure via screened Poisson on the mesh's own samples; new surface is labelled repair-generated
def makeWatertight(bundle: GeometryBundle, depth: int = 9) -> GeometryBundle:
    from yor.fusion.completion import poissonReconstruct

    # A built eyeglasses frame is already closed; a Poisson surface through it and the face would web the two together
    frame = bundle.get("glassesFrame")
    if frame is not None and frame.any() and bundle.isMesh:
        head, glasses = meshPart(bundle, ~frame.astype(bool)), meshPart(bundle, frame.astype(bool))
        closed = makeWatertight(head, depth)
        closed.setAttribute("glassesFrame", np.zeros(closed.count, np.uint8))
        return joinMeshes(closed, glasses)

    mesh = toTrimesh(bundle)
    points, faceIndex = mesh.sample(max(50000, 4 * len(mesh.vertices)), return_index=True)
    samples = GeometryBundle(points, units=bundle.units, metricCalibrated=bundle.metricCalibrated, scaleSource=bundle.scaleSource)
    samples.setAttribute("normals", mesh.face_normals[faceIndex])
    from scipy.spatial import cKDTree

    _, nearest = cKDTree(bundle.positions).query(points)
    for name in ("provenance", "confidence", "colors"):
        values = bundle.get(name)
        if values is not None:
            samples.setAttribute(name, values[nearest])
    closed = poissonReconstruct(samples, depth=depth, densityQuantile=0.0)
    cleaned, _ = cleanMesh(closed)
    # Degenerate-face removal can open pin-holes; close them with labelled fan fills
    from yor.fusion.completion import fillSmallHoles

    filled, _ = fillSmallHoles(cleaned)
    return filled


def scaleToUnits(bundle: GeometryBundle, scale: float, units: str, scaleSource: str, calibrated: bool) -> GeometryBundle:
    bundle.positions = (bundle.positions.astype(np.float64) * scale).astype(np.float32)
    bundle.units = units
    bundle.scaleSource = scaleSource
    bundle.metricCalibrated = calibrated
    return bundle


# Bust: keep everything above a cut plane (normal points into the kept side), cap it flat, and optionally add a plinth
def bustWithFlatBase(bundle: GeometryBundle, planeOrigin: np.ndarray, planeNormal: np.ndarray, baseThickness: float = 0.0) -> GeometryBundle:
    import trimesh

    mesh = toTrimesh(bundle)
    normal = np.asarray(planeNormal, float) / np.linalg.norm(planeNormal)
    cut = trimesh.intersections.slice_mesh_plane(mesh, plane_normal=normal, plane_origin=planeOrigin, cap=True)
    if baseThickness > 0:
        section = cut.section(plane_origin=planeOrigin, plane_normal=normal)
        if section is not None:
            planar, toWorld = section.to_2D()
            hull = trimesh.creation.extrude_polygon(planar.polygons_full[0].convex_hull if planar.polygons_full else planar.convex_hull, baseThickness)
            # Extrusion grows along +z of the section frame; flip so the plinth sits below the cut
            flip = np.eye(4)
            flip[2, 2] = -1
            hull.apply_transform(flip)
            hull.apply_transform(toWorld)
            if np.dot(hull.centroid - planeOrigin, normal) > 0:
                hull.apply_translation(-2 * np.dot(hull.centroid - planeOrigin, normal) * normal)
            cut = trimesh.util.concatenate([cut, hull])
    trimesh.repair.fix_normals(cut)
    result = fromTrimesh(cut, bundle, {"bustPlaneOrigin": np.asarray(planeOrigin).tolist(), "bustPlaneNormal": normal.tolist(), "baseThickness": baseThickness})
    return transferAttributes(bundle, result)


# Hollows a closed mesh by voxel erosion; returns outer shell plus inward-facing inner shell
def hollow(bundle: GeometryBundle, wallThickness: float, voxelSize: float | None = None) -> GeometryBundle:
    import trimesh
    from scipy import ndimage
    from skimage.measure import marching_cubes

    mesh = toTrimesh(bundle)
    if not mesh.is_watertight:
        raise ValueError("hollowing requires a watertight mesh")
    voxelSize = voxelSize or wallThickness / 3
    grid = mesh.voxelized(voxelSize).fill()
    solid = np.pad(grid.matrix, 1)
    # Euclidean distance to the outside, measured from voxel boundaries; the inner wall is its wallThickness level set
    depthField = (ndimage.distance_transform_edt(solid) - 0.5) * voxelSize
    if depthField.max() <= wallThickness:
        raise ValueError("wall thickness exceeds the model's half-thickness; nothing to hollow")
    vertices, faces, _, _ = marching_cubes(depthField.astype(np.float32), wallThickness)
    vertices = trimesh.transform_points(vertices - 1, grid.transform)
    innerMesh = trimesh.Trimesh(vertices, faces[:, ::-1], process=True)
    trimesh.repair.fix_normals(innerMesh)
    innerMesh.invert()
    combined = trimesh.util.concatenate([mesh, innerMesh])
    result = fromTrimesh(combined, bundle, {"wallThickness": wallThickness})
    return transferAttributes(bundle, result)


# Ray-based wall thickness: distance along the inward normal to the opposite surface
def estimateWallThickness(bundle: GeometryBundle, samples: int = 2000, seed: int = 0) -> float | None:
    mesh = toTrimesh(bundle)
    if not mesh.is_watertight:
        return None
    points, faceIndex = mesh.sample(samples, return_index=True, seed=seed)
    directions = -mesh.face_normals[faceIndex]
    origins = points + directions * 1e-4 * mesh.scale
    locations, rayIndex, _ = mesh.ray.intersects_location(origins, directions, multiple_hits=False)
    if len(rayIndex) == 0:
        return None
    distances = np.linalg.norm(locations - origins[rayIndex], axis=1)
    return float(np.percentile(distances, 1))


def printabilityReport(bundle: GeometryBundle, minWallThickness: float | None = None, checkSelfIntersection: bool = True) -> PrintabilityReport:
    mesh = toTrimesh(bundle)
    edges = mesh.edges_sorted
    _, edgeCounts = np.unique(edges, axis=0, return_counts=True)
    degenerate = int((~mesh.nondegenerate_faces()).sum())
    duplicate = int(len(mesh.faces) - len(mesh.unique_faces()))
    selfIntersecting = None
    vertexManifold = True
    if checkSelfIntersection:
        o3dMesh = toOpen3d(bundle)
        selfIntersecting = bool(o3dMesh.is_self_intersecting())
        vertexManifold = bool(o3dMesh.is_vertex_manifold())
    watertight = bool(mesh.is_watertight)
    report = PrintabilityReport(
        vertices=len(mesh.vertices), faces=len(mesh.faces), watertight=watertight, windingConsistent=bool(mesh.is_winding_consistent),
        edgeManifold=bool((edgeCounts <= 2).all()), vertexManifold=vertexManifold, selfIntersecting=selfIntersecting,
        boundaryEdges=int((edgeCounts == 1).sum()), degenerateFaces=degenerate, duplicateFaces=duplicate,
        components=len(mesh.split(only_watertight=False)) if len(mesh.faces) else 0,
        volume=float(abs(mesh.volume)) if watertight else None, surfaceArea=float(mesh.area),
        boundingBox=(mesh.bounds[1] - mesh.bounds[0]).tolist(), units=bundle.units, metricCalibrated=bundle.metricCalibrated,
    )
    if not watertight:
        report.issues.append(f"not watertight ({report.boundaryEdges} boundary edges)")
    if not report.edgeManifold:
        report.issues.append("non-manifold edges present")
    if not report.vertexManifold:
        report.issues.append("non-manifold vertices present")
    if selfIntersecting:
        report.issues.append("self-intersecting triangles")
    if degenerate:
        report.issues.append(f"{degenerate} degenerate faces")
    if not report.windingConsistent:
        report.issues.append("inconsistent face winding")
    if not bundle.metricCalibrated:
        report.issues.append("scale is not calibrated: physical dimensions are unknown (use fiducials or a known-size reference)")
    elif bundle.units == Units.ARBITRARY:
        report.issues.append("units are arbitrary")
    if minWallThickness is not None and watertight:
        thickness = estimateWallThickness(bundle)
        report.minWallThickness = thickness
        if thickness is not None and thickness < minWallThickness:
            report.issues.append(f"thinnest wall {thickness:.3g} {bundle.units} below required {minWallThickness:.3g}")
    return report


# The faces whose corners are all in the vertex mask, with their vertices and attributes
def meshPart(bundle: GeometryBundle, vertexMask: np.ndarray) -> GeometryBundle:
    keepFaces = vertexMask[bundle.faces].all(1)
    used = np.unique(bundle.faces[keepFaces])
    remap = np.full(bundle.count, -1, np.int64)
    remap[used] = np.arange(len(used))
    return GeometryBundle(bundle.positions[used], remap[bundle.faces[keepFaces]], attributes={k: v[used] for k, v in bundle.attributes.items()}, coordinateFrame=bundle.coordinateFrame,
                          units=bundle.units, metricCalibrated=bundle.metricCalibrated, scaleSource=bundle.scaleSource, modelRegistry=list(bundle.modelRegistry), metadata=dict(bundle.metadata))


# Two meshes as one bundle (separate shells); attributes both carry are kept
def joinMeshes(first: GeometryBundle, second: GeometryBundle) -> GeometryBundle:
    shared = set(first.attributes) & set(second.attributes)
    return GeometryBundle(np.concatenate([first.positions, second.positions]), np.concatenate([first.faces, second.faces + first.count]),
                          attributes={k: np.concatenate([first.attributes[k], second.attributes[k]]) for k in shared}, coordinateFrame=first.coordinateFrame, units=first.units,
                          metricCalibrated=first.metricCalibrated, scaleSource=first.scaleSource, modelRegistry=list(first.modelRegistry), metadata=dict(first.metadata))
