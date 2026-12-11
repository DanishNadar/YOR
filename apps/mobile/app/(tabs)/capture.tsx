import { reconstructionModes, unwrap, type Schemas } from "@yor/shared";
import { CameraView, useCameraPermissions } from "expo-camera";
import * as ImagePicker from "expo-image-picker";
import { useFocusEffect, useRouter } from "expo-router";
import { useCallback, useRef, useState } from "react";
import { ScrollView, Text, View } from "react-native";
import { Button, Chips, colors, Field, Panel, ProgressBar, styles } from "@/components/ui";
import { api, formatBytes } from "@/lib/api";
import { addToDraft, createDraft, deleteDraft, listDrafts, uploadDraft, type Draft, type UploadState } from "@/lib/drafts";
import { qualityHintsFromExif } from "@/lib/quality";

const subjects = ["object", "face", "person", "scene", "dynamic"] as const;
const modes = reconstructionModes.filter((m) => m.id !== "progressive").map((m) => m.id);
const profiles = ["fast", "balanced", "high-fidelity", "research"] as const;
const objectives = ["visual", "fabrication", "spatial", "dynamic", "research"] as const;
const samplings = ["native", "33.3 ms", "50 ms", "100 ms", "200 ms", "adaptive"] as const;

function samplingOption(choice: (typeof samplings)[number]) {
  if (choice === "native") return { strategy: "native", intervalMs: 0 };
  if (choice === "adaptive") return { strategy: "adaptive", intervalMs: 50 };
  return { strategy: "interval", intervalMs: parseFloat(choice) };
}

export default function CaptureScreen() {
  const router = useRouter();
  const cameraRef = useRef<CameraView>(null);
  const [permission, requestPermission] = useCameraPermissions();
  const [draft, setDraft] = useState<Draft | null>(null);
  const [drafts, setDrafts] = useState<Draft[]>([]);
  const [projectName, setProjectName] = useState("");
  const [subject, setSubject] = useState<(typeof subjects)[number]>("object");
  const [cameraOpen, setCameraOpen] = useState(false);
  const [cameraMode, setCameraMode] = useState<"picture" | "video">("picture");
  const [recording, setRecording] = useState(false);
  const [lastHints, setLastHints] = useState<string[]>([]);
  const [upload, setUpload] = useState<UploadState | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [mode, setMode] = useState<(typeof modes)[number]>("auto");
  const [profile, setProfile] = useState<(typeof profiles)[number]>("balanced");
  const [objective, setObjective] = useState<(typeof objectives)[number]>("visual");
  const [sampling, setSampling] = useState<(typeof samplings)[number]>("50 ms");
  const [recommendation, setRecommendation] = useState<{ mode: string; reasons: string[] } | null>(null);

  useFocusEffect(useCallback(() => setDrafts(listDrafts()), []));

  function ensureDraft(): Draft {
    if (draft) return draft;
    const created = createDraft(projectName || `Capture ${new Date().toLocaleString()}`, subject);
    setDraft(created);
    return created;
  }

  async function takePhoto() {
    const photo = await cameraRef.current?.takePictureAsync({ quality: 1, exif: true });
    if (!photo) return;
    const hints = qualityHintsFromExif(photo.exif, photo.width, photo.height);
    setLastHints(hints);
    setDraft(addToDraft(ensureDraft(), photo.uri, `photo_${Date.now()}.jpg`, "image/jpeg", { width: photo.width, height: photo.height, exif: photo.exif ?? null, capturedAt: Date.now() }, hints));
  }

  async function toggleRecording() {
    if (recording) {
      cameraRef.current?.stopRecording();
      return;
    }
    setRecording(true);
    try {
      const video = await cameraRef.current?.recordAsync();
      if (video) setDraft(addToDraft(ensureDraft(), video.uri, `video_${Date.now()}.mp4`, "video/mp4", { capturedAt: Date.now() }, []));
    } finally {
      setRecording(false);
    }
  }

  async function pickFromGallery() {
    const result = await ImagePicker.launchImageLibraryAsync({ mediaTypes: ["images", "videos"], allowsMultipleSelection: true, quality: 1, exif: true });
    if (result.canceled) return;
    let current = ensureDraft();
    for (const asset of result.assets) {
      const isVideo = asset.type === "video";
      const hints = isVideo ? [] : qualityHintsFromExif(asset.exif ?? undefined, asset.width, asset.height);
      current = addToDraft(current, asset.uri, asset.fileName ?? `${isVideo ? "video" : "image"}_${Date.now()}`, asset.mimeType ?? (isVideo ? "video/mp4" : "image/jpeg"), { width: asset.width, height: asset.height, durationMs: asset.duration ?? null, exif: asset.exif ?? null }, hints);
    }
    setDraft(current);
  }

  async function uploadAndPlan() {
    if (!draft) return;
    setBusy(true);
    setError(null);
    try {
      const uploaded = await uploadDraft(draft, setUpload);
      setDraft(uploaded);
      const plan = unwrap(await api().POST("/projects/{projectId}/plan", { params: { path: { projectId: uploaded.projectId! } }, body: { captureSessionIds: [uploaded.captureSessionId!], objective } }));
      setRecommendation(plan as unknown as { mode: string; reasons: string[] });
    } catch (caught) {
      setError(`${(caught as Error).message} — the draft is saved; retry resumes from the last stored part`);
    } finally {
      setBusy(false);
    }
  }

  async function launch() {
    if (!draft?.projectId || !draft.captureSessionId) return;
    setBusy(true);
    setError(null);
    try {
      const job = unwrap(
        await api().POST("/projects/{projectId}/reconstructions", {
          params: { path: { projectId: draft.projectId } },
          body: {
            mode: mode as Schemas["ReconstructionCreate"]["mode"],
            profile,
            objective,
            captureSessionIds: [draft.captureSessionId],
            observationIds: null,
            options: { video: samplingOption(sampling) },
            idempotencyKey: `${draft.captureSessionId}-${mode}-${profile}-${objective}`,
          },
        }),
      );
      deleteDraft(draft.id);
      setDraft(null);
      setRecommendation(null);
      router.push(`/job/${job.id}`);
    } catch (caught) {
      setError((caught as Error).message);
    } finally {
      setBusy(false);
    }
  }

  if (cameraOpen) {
    if (!permission?.granted)
      return (
        <View style={[styles.screen, { padding: 16, justifyContent: "center" }]}>
          <Text style={[styles.text, { marginBottom: 12 }]}>Camera access is needed to capture observations.</Text>
          <Button label="Allow camera" primary onPress={requestPermission} />
          <Button label="Back" onPress={() => setCameraOpen(false)} />
        </View>
      );
    return (
      <View style={{ flex: 1, backgroundColor: "black" }}>
        <CameraView ref={cameraRef} style={{ flex: 1 }} mode={cameraMode} facing="back" mute videoQuality="1080p" />
        {subject === "face" && (
          <View pointerEvents="none" style={{ position: "absolute", top: "18%", left: "22%", width: "56%", height: "52%", borderRadius: 999, borderWidth: 2, borderColor: colors.cyan, opacity: 0.8 }} />
        )}
        <View style={{ position: "absolute", top: 12, left: 12, right: 12 }}>
          <Text style={{ color: "white", fontSize: 12 }}>{draft?.items.length ?? 0} captured{subject === "face" ? " · keep the head inside the guide and move around it slowly; neutral expression" : " · overlap consecutive views by ~70%"}</Text>
          {lastHints.map((hint) => <Text key={hint} style={{ color: colors.amber, fontSize: 12 }}>{hint}</Text>)}
        </View>
        <View style={{ position: "absolute", bottom: 24, left: 12, right: 12 }}>
          <Chips options={["picture", "video"] as const} value={cameraMode} onChange={setCameraMode} />
          {cameraMode === "picture" ? <Button label="Capture photo" primary onPress={takePhoto} /> : <Button label={recording ? "Stop recording" : "Record video"} primary onPress={toggleRecording} />}
          <Button label="Done" onPress={() => setCameraOpen(false)} disabled={recording} />
        </View>
      </View>
    );
  }

  const pending = draft?.items.filter((item) => !item.observationId).length ?? 0;
  const totalBytes = draft?.items.reduce((sum, item) => sum + item.sizeBytes, 0) ?? 0;

  return (
    <ScrollView style={styles.screen} contentContainerStyle={{ padding: 12 }}>
      {!draft && (
        <Panel title="New capture">
          <Field label="Project name" value={projectName} onChangeText={setProjectName} placeholder="Untitled" />
          <Text style={styles.label}>Subject</Text>
          <Chips options={subjects} value={subject} onChange={setSubject} />
        </Panel>
      )}
      {!draft && drafts.length > 0 && (
        <Panel title="Resume a draft">
          {drafts.map((d) => (
            <View key={d.id} style={styles.row}>
              <Text style={styles.text} onPress={() => setDraft(d)}>{d.projectName} · {d.items.length} items</Text>
              <Text style={{ color: colors.danger }} onPress={() => { deleteDraft(d.id); setDrafts(listDrafts()); }}>delete</Text>
            </View>
          ))}
        </Panel>
      )}
      <Panel title="Observations" right={<Text style={styles.muted}>{draft?.items.length ?? 0} · {formatBytes(totalBytes)}</Text>}>
        <Button label="Open camera" onPress={() => setCameraOpen(true)} />
        <Button label="Import from library" onPress={pickFromGallery} />
        {draft?.items.slice(-8).map((item) => (
          <View key={item.name} style={{ paddingVertical: 4 }}>
            <Text style={styles.mono}>{item.name} · {formatBytes(item.sizeBytes)}{item.observationId ? " · stored" : ""}</Text>
            {item.qualityHints.map((hint) => <Text key={hint} style={{ color: colors.amber, fontSize: 11 }}>{hint}</Text>)}
          </View>
        ))}
        {upload && busy && (
          <View style={{ marginTop: 8 }}>
            <Text style={styles.muted}>Uploading {upload.item}/{upload.items} · {formatBytes(upload.sentBytes)} / {formatBytes(upload.totalBytes)}</Text>
            <ProgressBar value={upload.sentBytes / Math.max(upload.totalBytes, 1)} />
          </View>
        )}
        {draft && <Button label={pending ? `Upload ${pending} pending` : "Re-plan"} primary onPress={uploadAndPlan} busy={busy} disabled={!draft.items.length} />}
      </Panel>
      {recommendation && (
        <Panel title="Recommended pipeline">
          <Text style={[styles.text, { marginBottom: 4 }]}>{recommendation.mode}</Text>
          {recommendation.reasons.map((reason) => <Text key={reason} style={styles.muted}>• {reason}</Text>)}
        </Panel>
      )}
      {draft && !pending && draft.captureSessionId && (
        <Panel title="Configuration">
          <Text style={styles.label}>Mode</Text>
          <Chips options={modes} value={mode} onChange={setMode} />
          <Text style={styles.label}>Profile</Text>
          <Chips options={profiles} value={profile} onChange={setProfile} />
          <Text style={styles.label}>Objective</Text>
          <Chips options={objectives} value={objective} onChange={setObjective} />
          {draft.items.some((item) => item.contentType.startsWith("video/")) && (
            <>
              <Text style={styles.label}>Video sampling</Text>
              <Chips options={samplings} value={sampling} onChange={setSampling} />
            </>
          )}
          <Button label="Launch reconstruction" primary onPress={launch} busy={busy} />
        </Panel>
      )}
      {error && <Text style={{ color: colors.danger }}>{error}</Text>}
    </ScrollView>
  );
}
