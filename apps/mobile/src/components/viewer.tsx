import { Canvas } from "@react-three/fiber/native";
import { confidenceColor, provenanceColor } from "@yor/shared";
import { useEffect, useMemo, useRef, useState } from "react";
import { PanResponder, Text, View } from "react-native";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";
import { colors } from "./ui";

export type ColorMode = "vertex" | "confidence" | "provenance";

// React Native cannot decode embedded images, so drop textures from the GLB JSON chunk; the mesh also carries _color
function stripTextures(buffer: ArrayBuffer): ArrayBuffer {
  const view = new DataView(buffer);
  if (buffer.byteLength < 20 || view.getUint32(0, true) !== 0x46546c67) return buffer;
  const jsonLength = view.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, jsonLength)));
  if (!json.images) return buffer;
  delete json.images;
  delete json.textures;
  delete json.samplers;
  for (const material of json.materials ?? []) if (material.pbrMetallicRoughness) delete material.pbrMetallicRoughness.baseColorTexture;
  for (const mesh of json.meshes ?? []) for (const primitive of mesh.primitives ?? []) delete primitive.attributes.TEXCOORD_0;
  let encoded = new TextEncoder().encode(JSON.stringify(json));
  const padded = new Uint8Array(Math.ceil(encoded.length / 4) * 4).fill(0x20);
  padded.set(encoded);
  encoded = padded;
  const rest = new Uint8Array(buffer, 20 + jsonLength);
  const output = new Uint8Array(20 + encoded.length + rest.length);
  const header = new DataView(output.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, output.length, true);
  header.setUint32(12, encoded.length, true);
  header.setUint32(16, 0x4e4f534a, true);
  output.set(encoded, 20);
  output.set(rest, 20 + encoded.length);
  return output.buffer;
}

// Downloads the signed URL and parses in JS; GLTFLoader lowercases custom attributes (_provenance, _confidence, _color)
async function loadGeometry(url: string): Promise<THREE.BufferGeometry> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`download failed (${response.status})`);
  const buffer = await response.arrayBuffer();
  if (url.split("?")[0].toLowerCase().endsWith(".ply")) return new PLYLoader().parse(buffer);
  const gltf = await new GLTFLoader().parseAsync(stripTextures(buffer), "");
  let geometry: THREE.BufferGeometry | null = null;
  // The node transform turns reconstruction frames (y-down camera, z-up object) upright
  gltf.scene.updateMatrixWorld(true);
  gltf.scene.traverse((object) => {
    const mesh = object as THREE.Mesh;
    if (!geometry && mesh.isMesh) geometry = mesh.geometry.clone().applyMatrix4(mesh.matrixWorld);
  });
  if (!geometry) throw new Error("file contains no mesh");
  const loaded = geometry as THREE.BufferGeometry;
  const fallbackColor = loaded.getAttribute("_color");
  if (!loaded.getAttribute("color") && fallbackColor) loaded.setAttribute("color", fallbackColor);
  return loaded;
}

function colorize(geometry: THREE.BufferGeometry, mode: ColorMode): THREE.BufferGeometry {
  const display = geometry.clone();
  const count = geometry.getAttribute("position").count;
  if (mode === "vertex") return display;
  const source = geometry.getAttribute(mode === "confidence" ? "_confidence" : "_provenance");
  if (!source) {
    display.deleteAttribute("color");
    return display;
  }
  const values = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) values.set(mode === "confidence" ? confidenceColor(source.getX(i)) : provenanceColor(Math.round(source.getX(i))), i * 3);
  display.setAttribute("color", new THREE.BufferAttribute(values, 3));
  return display;
}

export function MeshViewer({ url, colorMode, wireframe }: { url: string | null; colorMode: ColorMode; wireframe: boolean }) {
  const [geometry, setGeometry] = useState<THREE.BufferGeometry | null>(null);
  const [error, setError] = useState<string | null>(null);
  const rotation = useRef({ x: -0.3, y: 0.6, zoom: 1 });
  const [, setTick] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setGeometry(null);
    setError(null);
    if (!url) return;
    loadGeometry(url)
      .then((loaded) => {
        if (cancelled) return;
        loaded.computeBoundingBox();
        if (!loaded.getAttribute("normal") && loaded.index) loaded.computeVertexNormals();
        setGeometry(loaded);
      })
      .catch((caught) => !cancelled && setError((caught as Error).message));
    return () => {
      cancelled = true;
    };
  }, [url]);

  const display = useMemo(() => (geometry ? colorize(geometry, colorMode) : null), [geometry, colorMode]);
  const bounds = geometry?.boundingBox;
  const center = bounds ? bounds.getCenter(new THREE.Vector3()) : new THREE.Vector3();
  const radius = bounds ? Math.max(bounds.getSize(new THREE.Vector3()).length() / 2, 1e-3) : 1;
  const hasColor = !!display?.getAttribute("color");

  const responder = useMemo(
    () =>
      PanResponder.create({
        onStartShouldSetPanResponder: () => true,
        onPanResponderMove: (_, gesture) => {
          if (gesture.numberActiveTouches === 2) rotation.current.zoom = Math.min(5, Math.max(0.2, rotation.current.zoom * (1 - gesture.vy * 0.05)));
          else {
            rotation.current.y += gesture.vx * 0.08;
            rotation.current.x += gesture.vy * 0.08;
          }
          setTick((t) => t + 1);
        },
      }),
    [],
  );

  return (
    <View style={{ flex: 1, backgroundColor: "#101215" }} {...responder.panHandlers}>
      {display && (
        <Canvas camera={{ position: [0, 0, radius * 2.6], near: radius / 1000, far: radius * 100 }}>
          <ambientLight intensity={0.55} />
          <directionalLight position={[radius * 3, radius * 4, radius * 2]} intensity={1.1} />
          <group rotation={[rotation.current.x, rotation.current.y, 0]} scale={rotation.current.zoom}>
            <group position={center.clone().negate()}>
              {display.index ? (
                <mesh geometry={display}>
                  <meshStandardMaterial vertexColors={hasColor} color={hasColor ? 0xffffff : 0xa9b4c2} wireframe={wireframe} side={THREE.DoubleSide} roughness={0.8} />
                </mesh>
              ) : (
                <points geometry={display}>
                  <pointsMaterial size={2} sizeAttenuation={false} vertexColors={hasColor} color={hasColor ? 0xffffff : 0x9fb3c8} />
                </points>
              )}
            </group>
          </group>
        </Canvas>
      )}
      {!url && <Text style={{ color: colors.muted, textAlign: "center", marginTop: 40 }}>No geometry yet</Text>}
      {url && !geometry && !error && <Text style={{ color: colors.muted, textAlign: "center", marginTop: 40 }}>Downloading geometry…</Text>}
      {error && <Text style={{ color: colors.danger, textAlign: "center", marginTop: 40 }}>{error}</Text>}
    </View>
  );
}
