"use client";

import { Line, OrbitControls } from "@react-three/drei";
import { Canvas, type ThreeEvent } from "@react-three/fiber";
import { confidenceColor, provenanceColor } from "@yor/shared";
import { useEffect, useMemo, useState } from "react";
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

async function loadGeometry(url: string): Promise<THREE.BufferGeometry> {
  if (url.split("?")[0].toLowerCase().endsWith(".ply")) return new PLYLoader().loadAsync(url);
  const gltf = await new GLTFLoader().loadAsync(url);
  let found: THREE.BufferGeometry | null = null;
  // Geometry stays in the reconstruction frame so camera frustums line up; the viewer applies the sidecar orientation itself
  gltf.scene.traverse((object) => {
    const mesh = object as THREE.Mesh;
    if (!found && mesh.isMesh) found = mesh.geometry.clone();
  });
  if (!found) throw new Error("GLB contains no mesh");
  return found;
}

function useGeometry(url: string | null) {
  const [geometry, setGeometry] = useState<THREE.BufferGeometry | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    setGeometry(null);
    setError(null);
    if (!url) return;
    loadGeometry(url)
      .then((loaded) => {
        if (cancelled) return;
        if (!loaded.getAttribute("normal") && loaded.index) loaded.computeVertexNormals();
        loaded.computeBoundingBox();
        setGeometry(loaded);
      })
      .catch((caught) => !cancelled && setError((caught as Error).message));
    return () => {
      cancelled = true;
    };
  }, [url]);
  return { geometry, error };
}

function colorsFor(geometry: THREE.BufferGeometry, mode: ColorMode): Float32Array | null {
  const count = geometry.getAttribute("position").count;
  const output = new Float32Array(count * 3);
  if (mode === "vertex") {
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

function MeshLayer({ geometry, props, onPick }: { geometry: THREE.BufferGeometry; props: ViewerProps; onPick: (point: THREE.Vector3) => void }) {
  const colors = useMemo(() => colorsFor(geometry, props.colorMode), [geometry, props.colorMode]);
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

  if (!isMesh)
    return (
      <points geometry={display} onClick={click}>
        <pointsMaterial size={0.6} sizeAttenuation={false} vertexColors={!!colors} color={colors ? 0xffffff : 0x9fb3c8} />
      </points>
    );
  return (
    <>
      <mesh ref={setMesh} geometry={display} onClick={click}>
        <meshStandardMaterial vertexColors={!!colors} color={colors ? 0xffffff : 0xa9b4c2} wireframe={props.wireframe} side={THREE.DoubleSide} roughness={0.8} metalness={0} flatShading={false} />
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

  return (
    <div className="relative h-full w-full">
      <Canvas camera={{ position: startPosition, near: radius / 1000, far: radius * 100 }} key={`${props.meshUrl ?? props.pointCloudUrl ?? "empty"}-${props.view ? "oriented" : "raw"}`}>
        <color attach="background" args={["#101215"]} />
        <ambientLight intensity={0.55} />
        <directionalLight position={[radius * 3, radius * 4, radius * 2]} intensity={1.1} />
        <directionalLight position={[-radius * 3, -radius, -radius * 2]} intensity={0.35} />
        <group position={center.clone().negate()}>
          <group matrix={orientation} matrixAutoUpdate={false}>
          {geometry && <MeshLayer geometry={geometry} props={props} onPick={(point) => setPicks((current) => (current.length >= 2 ? [point] : [...current, point]))} />}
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
        <OrbitControls makeDefault enableDamping />
      </Canvas>
      {!props.meshUrl && !props.pointCloudUrl && <div className="muted absolute inset-0 flex items-center justify-center text-[13px]">No geometry available yet</div>}
      {primary.error && <div className="absolute left-3 top-3 text-[12px]" style={{ color: "var(--color-danger)" }}>Failed to load geometry: {primary.error}</div>}
      {props.meshUrl && !geometry && !primary.error && <div className="muted absolute left-3 top-3 text-[12px]">Loading geometry…</div>}
    </div>
  );
}
