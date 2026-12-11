from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from yor.core.cameras import CameraPose, interpolatePose
from yor.core.representation import GeometryBundle, Provenance


# Screened Poisson; vertices far from any input sample are labelled REPAIR_GENERATED so they never pass as measured
def poissonReconstruct(points: GeometryBundle, depth: int = 9, densityQuantile: float = 0.02, supportRadiusFactor: float = 2.5) -> GeometryBundle:
    import open3d as o3d

    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.positions.astype(np.float64)))
    normals = points.get("normals")
    if normals is not None:
        cloud.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))
    else:
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=20))
        cloud.orient_normals_consistent_tangent_plane(15)
    colors = points.get("colors")
    if colors is not None:
        cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=depth)
    densities = np.asarray(densities)
    if densityQuantile > 0:
        mesh.remove_vertices_by_mask(densities < np.quantile(densities, densityQuantile))
    mesh.remove_unreferenced_vertices()
    vertices = np.asarray(mesh.vertices)
    tree = cKDTree(points.positions)
    spacing = np.median(tree.query(points.positions, k=2)[0][:, 1])
    distance, nearest = tree.query(vertices)
    supported = distance <= supportRadiusFactor * spacing
    sourceProvenance = points.get("provenance")
    provenance = np.where(supported, sourceProvenance[nearest] if sourceProvenance is not None else int(Provenance.UNKNOWN), int(Provenance.REPAIR_GENERATED)).astype(np.uint8)
    bundle = GeometryBundle(vertices, np.asarray(mesh.triangles), coordinateFrame=points.coordinateFrame, units=points.units, metricCalibrated=points.metricCalibrated, scaleSource=points.scaleSource, metadata={**{k: v for k, v in points.metadata.items() if k == "cameraScale"}, "source": "poisson", "depth": depth})
    mesh.compute_vertex_normals()
    bundle.setAttribute("normals", np.asarray(mesh.vertex_normals))
    bundle.setAttribute("provenance", provenance)
    sourceConfidence = points.get("confidence")
    confidence = np.where(supported, sourceConfidence[nearest] if sourceConfidence is not None else 0.5, 0.0)
    bundle.setAttribute("confidence", confidence)
    bundle.setAttribute("uncertainty", (distance / max(spacing, 1e-12)).astype(np.float32))
    if mesh.has_vertex_colors():
        bundle.setAttribute("colors", (np.asarray(mesh.vertex_colors) * 255).clip(0, 255).astype(np.uint8))
    return bundle


# Removes completion-only faces: a face survives if all its vertices carry observed provenance
def measuredOnlyMesh(mesh: GeometryBundle) -> GeometryBundle:
    provenance = mesh.get("provenance")
    if provenance is None:
        raise ValueError("mesh has no provenance attribute")
    observed = np.isin(provenance, [int(p) for p in Provenance if p.isObserved])
    keepFaces = observed[mesh.faces].all(axis=1)
    usedVertices = np.unique(mesh.faces[keepFaces])
    remap = -np.ones(mesh.count, dtype=np.int64)
    remap[usedVertices] = np.arange(len(usedVertices))
    return GeometryBundle(
        mesh.positions[usedVertices], remap[mesh.faces[keepFaces]], {k: v[usedVertices] for k, v in mesh.attributes.items()},
        mesh.coordinateFrame, mesh.units, mesh.metricCalibrated, mesh.scaleSource, list(mesh.modelRegistry), {**mesh.metadata, "variant": "measuredOnly"},
    )


# Fills missing camera poses between registered neighbours via SLERP; returned flags mark interpolated entries
def fillMissingPoses(poses: list[CameraPose | None], timestamps: np.ndarray) -> tuple[list[CameraPose | None], np.ndarray]:
    filled = list(poses)
    interpolated = np.zeros(len(poses), dtype=bool)
    known = [i for i, p in enumerate(poses) if p is not None]
    for i, pose in enumerate(poses):
        if pose is not None:
            continue
        before = [k for k in known if k < i]
        after = [k for k in known if k > i]
        if not before or not after:
            continue
        a, b = before[-1], after[0]
        t = (timestamps[i] - timestamps[a]) / max(timestamps[b] - timestamps[a], 1e-9)
        filled[i] = interpolatePose(poses[a], poses[b], float(t))
        interpolated[i] = True
    return filled, interpolated


# Fills boundary loops with fan triangulation and labels new vertices INTERPOLATED
def fillSmallHoles(mesh: GeometryBundle, maxHoleEdges: int = 64) -> tuple[GeometryBundle, int]:
    import trimesh

    tm = trimesh.Trimesh(mesh.positions, mesh.faces, process=False)
    edges = tm.edges_sorted
    uniqueEdges, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = uniqueEdges[counts == 1]
    if len(boundary) == 0:
        return mesh, 0
    import networkx as nx

    graph = nx.Graph()
    graph.add_edges_from(boundary.tolist())
    positions = mesh.positions.astype(np.float64)
    newFaces, newVertices = [], []
    filled = 0
    for component in nx.connected_components(graph):
        sub = graph.subgraph(component)
        if len(component) > maxHoleEdges or any(d != 2 for _, d in sub.degree()):
            continue
        cycle = [edge[0] for edge in nx.find_cycle(sub)]
        centerIndex = len(positions) + len(newVertices)
        newVertices.append(positions[cycle].mean(axis=0))
        for a, b in zip(cycle, cycle[1:] + cycle[:1]):
            newFaces.append([a, b, centerIndex])
        filled += 1
    if not newVertices:
        return mesh, 0
    allPositions = np.vstack([positions, np.array(newVertices)])
    allFaces = np.vstack([mesh.faces, np.array(newFaces)])
    attributes = {}
    for name, values in mesh.attributes.items():
        if name == "provenance":
            extra = np.full(len(newVertices), int(Provenance.INTERPOLATED), dtype=values.dtype)
        elif name == "confidence":
            extra = np.zeros(len(newVertices), dtype=values.dtype)
        else:
            extra = np.repeat(values[:1] * 0, len(newVertices), axis=0)
        attributes[name] = np.concatenate([values, extra])
    if "provenance" not in attributes:
        attributes["provenance"] = np.concatenate([np.full(mesh.count, int(Provenance.UNKNOWN), np.uint8), np.full(len(newVertices), int(Provenance.INTERPOLATED), np.uint8)])
    result = GeometryBundle(allPositions, allFaces, attributes, mesh.coordinateFrame, mesh.units, mesh.metricCalibrated, mesh.scaleSource, list(mesh.modelRegistry), dict(mesh.metadata))
    # Fix winding of fill faces to agree with neighbours
    tmFilled = trimesh.Trimesh(result.positions, result.faces, process=False)
    trimesh.repair.fix_winding(tmFilled)
    result.faces = np.asarray(tmFilled.faces, dtype=np.int64)
    return result, filled
