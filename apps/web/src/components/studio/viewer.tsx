"use client";

import { CameraControls, Line } from "@react-three/drei";
import { Canvas, type ThreeEvent } from "@react-three/fiber";
import { confidenceColor, provenanceColor } from "@yor/shared";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";
import { VertexNormalsHelper } from "three/examples/jsm/helpers/VertexNormalsHelper.js";

export type ColorMode = "vertex" | "confidence" | "provenance" | "observations" | "solid";

export interface CameraMarker {
  name: string;
  center: [number, number, number];
  rotation: number[][];
  anomaly?: number;
}

// Rotation into +y-up with the capture camera looking down -z, and where that camera was (mesh sidecar "view")
export interface ViewOrientation {
  rotation: number[][];
  origin: number[] | null;
}

export interface ViewerProps {
  meshUrl: string | null;
  view: ViewOrientation | null;
  pointCloudUrl: string | null;
  compareUrl: string | null;
  colorMode: ColorMode;
  wireframe: boolean;
  showPoints: boolean;
  showNormals: boolean;
  showBounds: boolean;
  showCameras: boolean;
  measuring: boolean;
  cameras: CameraMarker[];
  highlightCamera: string | null;
  units: string;
  onMeshInfo?: (info: MeshInfo) => void;
  onMeasure?: (distance: number | null) => void;
}

export interface MeshInfo {
  vertices: number;
  faces: number;
  size: [number, number, number];
  attributes: string[];
  provenanceCounts: Record<number, number>;
}

// GLTFLoader lowercases custom attribute names (_provenance, _confidence, _observationcount)
function findAttribute(geometry: THREE.BufferGeometry, name: string) {
  return geometry.getAttribute(name) ?? geometry.getAttribute(name.toLowerCase());
}

interface Loaded {
  geometry: THREE.BufferGeometry;
  texture: THREE.Texture | null;
}

async function loadGeometry(url: string): Promise<Loaded> {
  if (url.split("?")[0].toLowerCase().endsWith(".ply")) return { geometry: await new PLYLoader().loadAsync(url), texture: null };
  const gltf = await new GLTFLoader().loadAsync(url);
  let found: Loaded | null = null;
  // Geometry stays in the reconstruction frame so camera frustums line up; the viewer applies the sidecar orientation itself
  gltf.scene.traverse((object) => {
    const mesh = object as THREE.Mesh;
    if (found || !mesh.isMesh) return;
    const material = (Array.isArray(mesh.material) ? mesh.material[0] : mesh.material) as THREE.MeshStandardMaterial;
    found = { geometry: mesh.geometry.clone(), texture: material?.map ?? null };
  });
  if (!found) throw new Error("GLB contains no mesh");
  return found;
}

function useGeometry(url: string | null) {
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    setLoaded(null);
    setError(null);
    if (!url) return;
    loadGeometry(url)
      .then((result) => {
        if (cancelled) return;
        if (!result.geometry.getAttribute("normal") && result.geometry.index) result.geometry.computeVertexNormals();
        result.geometry.computeBoundingBox();
        result.geometry.computeBoundingSphere();
        if (result.texture) result.texture.anisotropy = 8;
        setLoaded(result);
      })
      .catch((caught) => !cancelled && setError((caught as Error).message));
    return () => {
      cancelled = true;
    };
  }, [url]);
  return { geometry: loaded?.geometry ?? null, texture: loaded?.texture ?? null, error };
}

function colorsFor(geometry: THREE.BufferGeometry, mode: ColorMode, textured: boolean): Float32Array | null {
  const count = geometry.getAttribute("position").count;
  const output = new Float32Array(count * 3);
  if (mode === "vertex") {
    if (textured) return null;
    const color = geometry.getAttribute("color");
    if (!color) return null;
    for (let i = 0; i < count; i++) output.set([color.getX(i), color.getY(i), color.getZ(i)], i * 3);
    return output;
  }
  const source = mode === "confidence" ? findAttribute(geometry, "_confidence") : mode === "provenance" ? findAttribute(geometry, "_provenance") : mode === "observations" ? findAttribute(geometry, "_observationCount") : null;
  if (!source) return null;
  let maximum = 1;
  if (mode === "observations") for (let i = 0; i < count; i++) maximum = Math.max(maximum, source.getX(i));
  for (let i = 0; i < count; i++) {
    const value = source.getX(i);
    const rgb = mode === "provenance" ? provenanceColor(Math.round(value)) : confidenceColor(mode === "observations" ? value / maximum : value);
    output.set(rgb, i * 3);
  }
  return output;
}

function MeshLayer({ geometry, texture, props, onPick, onFocus }: { geometry: THREE.BufferGeometry; texture: THREE.Texture | null; props: ViewerProps; onPick: (point: THREE.Vector3) => void; onFocus: (point: THREE.Vector3) => void }) {
  const showTexture = !!texture && props.colorMode === "vertex";
  const colors = useMemo(() => colorsFor(geometry, props.colorMode, !!texture), [geometry, props.colorMode, texture]);
  const display = useMemo(() => {
    const copy = geometry.clone();
    if (colors) copy.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    else copy.deleteAttribute("color");
    return copy;
  }, [geometry, colors]);
  const [mesh, setMesh] = useState<THREE.Mesh | null>(null);
  const normalsHelper = useMemo(() => {
    if (!mesh || !props.showNormals || !geometry.index) return null;
    const box = geometry.boundingBox!;
    return new VertexNormalsHelper(mesh, box.getSize(new THREE.Vector3()).length() * 0.01, 0x2bb3c0);
  }, [mesh, props.showNormals, geometry]);
  const isMesh = !!geometry.index;

  function click(event: ThreeEvent<MouseEvent>) {
    if (!props.measuring) return;
    event.stopPropagation();
    onPick(event.point.clone());
  }

  function doubleClick(event: ThreeEvent<MouseEvent>) {
    event.stopPropagation();
    onFocus(event.point.clone());
  }

  if (!isMesh)
    return (
      <points geometry={display} onClick={click} onDoubleClick={doubleClick}>
        <pointsMaterial size={0.6} sizeAttenuation={false} vertexColors={!!colors} color={colors ? 0xffffff : 0x9fb3c8} />
      </points>
    );
  return (
    <>
      <mesh ref={setMesh} geometry={display} onClick={click} onDoubleClick={doubleClick}>
        <meshStandardMaterial key={showTexture ? "textured" : "plain"} map={showTexture ? texture : null} vertexColors={!!colors} color={colors || showTexture ? 0xffffff : 0xa9b4c2} wireframe={props.wireframe} side={THREE.DoubleSide} roughness={0.9} metalness={0} />
      </mesh>
      {props.showPoints && (
        <points geometry={display}>
          <pointsMaterial size={1.5} sizeAttenuation={false} color={0x2bb3c0} />
        </points>
      )}
      {normalsHelper && <primitive object={normalsHelper} />}
    </>
  );
}

function CameraFrustums({ cameras, highlight, scale }: { cameras: CameraMarker[]; highlight: string | null; scale: number }) {
  const trajectory = cameras.map((camera) => new THREE.Vector3(...camera.center));
  return (
    <>
      {trajectory.length > 1 && <Line points={trajectory} color="#2bb3c0" lineWidth={1} transparent opacity={0.6} />}
      {cameras.map((camera) => {
        // Rows of the world-to-camera rotation are the camera axes in world coordinates
        const right = new THREE.Vector3(...(camera.rotation[0] as [number, number, number]));
        const down = new THREE.Vector3(...(camera.rotation[1] as [number, number, number]));
        const forward = new THREE.Vector3(...(camera.rotation[2] as [number, number, number]));
        const origin = new THREE.Vector3(...camera.center);
        const corner = (sx: number, sy: number) => origin.clone().add(forward.clone().multiplyScalar(scale)).add(right.clone().multiplyScalar(sx * scale * 0.6)).add(down.clone().multiplyScalar(sy * scale * 0.45));
        const corners = [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)];
        const anomalous = (camera.anomaly ?? 0) > 1;
        const color = camera.name === highlight ? "#ffffff" : anomalous ? "#e0a030" : "#2f7fd8";
        return <Line key={camera.name} points={[origin, corners[0], corners[1], origin, corners[2], corners[3], origin, corners[0], corners[3], corners[2], corners[1]]} color={color} lineWidth={camera.name === highlight ? 2 : 1} />;
      })}
    </>
  );
}

export function Viewer(props: ViewerProps) {
  const primary = useGeometry(props.meshUrl ?? props.pointCloudUrl);
  const compare = useGeometry(props.compareUrl);
  const [picks, setPicks] = useState<THREE.Vector3[]>([]);
  const geometry = primary.geometry;
  const controls = useRef<CameraControls | null>(null);
  const container = useRef<HTMLDivElement | null>(null);

  useEffect(() => setPicks([]), [props.measuring, props.meshUrl]);
  useEffect(() => {
    if (!geometry || !props.onMeshInfo) return;
    const size = geometry.boundingBox!.getSize(new THREE.Vector3());
    const provenance = findAttribute(geometry, "_provenance");
    const provenanceCounts: Record<number, number> = {};
    if (provenance) for (let i = 0; i < provenance.count; i++) provenanceCounts[Math.round(provenance.getX(i))] = (provenanceCounts[Math.round(provenance.getX(i))] ?? 0) + 1;
    props.onMeshInfo({
      vertices: geometry.getAttribute("position").count,
      faces: geometry.index ? geometry.index.count / 3 : 0,
      size: [size.x, size.y, size.z],
      attributes: Object.keys(geometry.attributes),
      provenanceCounts,
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [geometry]);
  useEffect(() => {
    props.onMeasure?.(picks.length === 2 ? picks[0].distanceTo(picks[1]) : null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [picks]);

  const bounds = geometry?.boundingBox ?? null;
  const orientation = useMemo(() => {
    const matrix = new THREE.Matrix4();
    const r = props.view?.rotation;
    if (r) matrix.set(r[0][0], r[0][1], r[0][2], 0, r[1][0], r[1][1], r[1][2], 0, r[2][0], r[2][1], r[2][2], 0, 0, 0, 0, 1);
    return matrix;
  }, [props.view]);
  const orientedBounds = bounds ? bounds.clone().applyMatrix4(orientation) : null;
  const center = orientedBounds ? orientedBounds.getCenter(new THREE.Vector3()) : new THREE.Vector3();
  const radius = orientedBounds ? Math.max(orientedBounds.getSize(new THREE.Vector3()).length() / 2, 1e-3) : 1;
  // Open on the capture viewpoint when it is known: from the centre toward where the photo was taken
  const startPosition = useMemo<[number, number, number]>(() => {
    if (!props.view) return [radius * 2, radius * 1.2, radius * 2];
    const toCapture = props.view.origin ? new THREE.Vector3(...(props.view.origin as [number, number, number])).applyMatrix4(orientation).sub(center) : new THREE.Vector3();
    const direction = toCapture.length() > radius * 1e-3 ? toCapture.normalize() : new THREE.Vector3(0, 0.15, 1).normalize();
    return direction.multiplyScalar(radius * 2.4).toArray() as [number, number, number];
  }, [props.view, orientation, center, radius]);
  const textured = !!primary.texture && props.colorMode === "vertex";

  // The scene is recentred on the oriented bounds, so the natural pivot is the origin
  function resetView() {
    controls.current?.setLookAt(...startPosition, 0, 0, 0, true);
  }
  function fitView() {
    controls.current?.fitToSphere(new THREE.Sphere(new THREE.Vector3(), radius), true);
  }
  // Presets are relative to the capture camera: front is where the photo or first frame was taken from
  function presetView(azimuth: number, polar: number) {
    const distance = Math.max(controls.current?.distance ?? radius * 2.4, radius * 1.2);
    const target = controls.current?.getTarget(new THREE.Vector3()) ?? new THREE.Vector3();
    const offset = new THREE.Vector3().setFromSphericalCoords(distance, polar, azimuth + Math.atan2(startPosition[0], startPosition[2]));
    controls.current?.setLookAt(target.x + offset.x, target.y + offset.y, target.z + offset.z, target.x, target.y, target.z, true);
  }
  function focusOn(point: THREE.Vector3) {
    const current = controls.current;
    if (!current) return;
    current.setTarget(point.x, point.y, point.z, true);
    current.dollyTo(Math.max(current.distance * 0.6, radius * 0.25), true);
  }
  function keyDown(event: React.KeyboardEvent) {
    const current = controls.current;
    if (!current) return;
    const step = radius * 0.08;
    const actions: Record<string, () => unknown> = {
      ArrowLeft: () => current.rotate(-Math.PI / 24, 0, true), ArrowRight: () => current.rotate(Math.PI / 24, 0, true),
      ArrowUp: () => current.rotate(0, -Math.PI / 24, true), ArrowDown: () => current.rotate(0, Math.PI / 24, true),
      w: () => current.forward(step, true), s: () => current.forward(-step, true), a: () => current.truck(-step, 0, true), d: () => current.truck(step, 0, true),
      q: () => current.elevate(-step, true), e: () => current.elevate(step, true),
      "+": () => current.dolly(step * 2, true), "=": () => current.dolly(step * 2, true), "-": () => current.dolly(-step * 2, true),
      f: fitView, r: resetView, "1": () => presetView(0, Math.PI / 2), "2": () => presetView(Math.PI / 2, Math.PI / 2), "3": () => presetView(Math.PI, Math.PI / 2), "4": () => presetView(-Math.PI / 2, Math.PI / 2), "5": () => presetView(0, 0.001),
    };
    const action = actions[event.key.length === 1 ? event.key.toLowerCase() : event.key];
    if (!action) return;
    event.preventDefault();
    action();
  }

  return (
    <div ref={container} className="relative h-full w-full outline-none" tabIndex={0} onKeyDown={keyDown} onPointerDown={() => container.current?.focus({ preventScroll: true })}>
      <Canvas flat dpr={[1, 2]} camera={{ position: startPosition, near: radius / 1000, far: radius * 100 }} key={`${props.meshUrl ?? props.pointCloudUrl ?? "empty"}-${props.view ? "oriented" : "raw"}`}>
        <color attach="background" args={["#101215"]} />
        {/* A photo texture already carries its shading, so lighting stays soft there and only hints at shape */}
        <hemisphereLight args={["#ffffff", "#3a3f47", textured ? 1.6 : 0.8]} />
        <directionalLight position={[radius * 3, radius * 4, radius * 2]} intensity={textured ? 0.6 : 1.4} />
        <directionalLight position={[-radius * 3, -radius, -radius * 2]} intensity={textured ? 0.2 : 0.4} />
        <group position={center.clone().negate()}>
          <group matrix={orientation} matrixAutoUpdate={false}>
          {geometry && <MeshLayer geometry={geometry} texture={primary.texture} props={props} onFocus={focusOn} onPick={(point) => setPicks((current) => (current.length >= 2 ? [point] : [...current, point]))} />}
          {compare.geometry && (
            <mesh geometry={compare.geometry}>
              <meshBasicMaterial color="#e0a030" wireframe transparent opacity={0.35} />
            </mesh>
          )}
          {props.showBounds && bounds && <box3Helper args={[bounds, new THREE.Color("#5b6370")]} />}
          {props.showCameras && props.cameras.length > 0 && <CameraFrustums cameras={props.cameras} highlight={props.highlightCamera} scale={radius * 0.08} />}
          </group>
        </group>
        <group>
          {picks.map((point, index) => (
            <mesh key={index} position={point}>
              <sphereGeometry args={[radius * 0.01, 12, 12]} />
              <meshBasicMaterial color="#e0a030" />
            </mesh>
          ))}
          {picks.length === 2 && <Line points={picks} color="#e0a030" lineWidth={2} />}
        </group>
        <CameraControls ref={controls} makeDefault smoothTime={0.18} draggingSmoothTime={0.08} dollyToCursor minDistance={radius * 0.02} maxDistance={radius * 40} dollySpeed={0.6} truckSpeed={1.6} />
      </Canvas>
      {geometry && (
        <div className="absolute right-3 top-3 flex flex-col items-end gap-1.5 text-[11px]">
          <div className="panel flex gap-1 p-1" style={{ background: "color-mix(in srgb, var(--surface-1) 85%, transparent)" }}>
            {[["Front", 0, Math.PI / 2], ["Right", Math.PI / 2, Math.PI / 2], ["Back", Math.PI, Math.PI / 2], ["Left", -Math.PI / 2, Math.PI / 2], ["Top", 0, 0.001]].map(([label, azimuth, polar]) => (
              <button key={label as string} className="btn !px-2 !py-0.5" onClick={() => presetView(azimuth as number, polar as number)}>{label}</button>
            ))}
            <button className="btn !px-2 !py-0.5" onClick={fitView}>Fit</button>
            <button className="btn !px-2 !py-0.5" onClick={resetView}>Reset</button>
          </div>
          <div className="muted text-right leading-tight">drag rotate · right-drag pan · scroll zoom to cursor<br />double-click focus · arrows orbit · WASD/QE move · F fit · R reset · 1–5 views</div>
        </div>
      )}
      {!props.meshUrl && !props.pointCloudUrl && <div className="muted absolute inset-0 flex items-center justify-center text-[13px]">No geometry available yet</div>}
      {primary.error && <div className="absolute left-3 top-3 text-[12px]" style={{ color: "var(--color-danger)" }}>Failed to load geometry: {primary.error}</div>}
      {props.meshUrl && !geometry && !primary.error && <div className="muted absolute left-3 top-3 text-[12px]">Loading geometry…</div>}
    </div>
  );
}
