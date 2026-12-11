import { resumableUpload, unwrap } from "@yor/shared";
import { Directory, File, FileMode, Paths } from "expo-file-system";
import { api, apiBaseUrl, tokenStore } from "./api";

export interface DraftItem {
  name: string;
  contentType: string;
  sizeBytes: number;
  sensorMetadata: Record<string, unknown>;
  uploadId?: string;
  observationId?: string;
  qualityHints: string[];
}

export interface Draft {
  id: string;
  projectId: string | null;
  projectName: string;
  subjectType: "object" | "face" | "person" | "scene" | "dynamic";
  captureSessionId: string | null;
  createdAt: string;
  items: DraftItem[];
}

const draftsRoot = () => new Directory(Paths.document, "drafts");

function draftDir(id: string) {
  return new Directory(draftsRoot(), id);
}

export function createDraft(projectName: string, subjectType: Draft["subjectType"], projectId: string | null = null): Draft {
  const draft: Draft = { id: `${Date.now()}`, projectId, projectName, subjectType, captureSessionId: null, createdAt: new Date().toISOString(), items: [] };
  draftDir(draft.id).create({ intermediates: true, idempotent: true });
  saveDraft(draft);
  return draft;
}

export function saveDraft(draft: Draft) {
  const file = new File(draftDir(draft.id), "draft.json");
  file.write(JSON.stringify(draft));
}

export function listDrafts(): Draft[] {
  const root = draftsRoot();
  if (!root.exists) return [];
  return root
    .list()
    .filter((entry): entry is Directory => entry instanceof Directory)
    .map((dir) => new File(dir, "draft.json"))
    .filter((file) => file.exists)
    .map((file) => JSON.parse(file.textSync()) as Draft)
    .sort((a, b) => b.createdAt.localeCompare(a.createdAt));
}

export function deleteDraft(id: string) {
  const dir = draftDir(id);
  if (dir.exists) dir.delete();
}

// Copies a captured or picked file into the draft folder so it survives app restarts and cache purges
export function addToDraft(draft: Draft, sourceUri: string, name: string, contentType: string, sensorMetadata: Record<string, unknown>, qualityHints: string[]): Draft {
  const source = new File(sourceUri);
  const safeName = `${draft.items.length.toString().padStart(5, "0")}_${name.replace(/[^\w.-]/g, "_")}`;
  const target = new File(draftDir(draft.id), safeName);
  source.copy(target);
  const updated = { ...draft, items: [...draft.items, { name: safeName, contentType, sizeBytes: target.size ?? 0, sensorMetadata, qualityHints }] };
  saveDraft(updated);
  return updated;
}

export function draftFileUri(draft: Draft, item: DraftItem): string {
  return new File(draftDir(draft.id), item.name).uri;
}

export interface UploadState {
  item: number;
  items: number;
  sentBytes: number;
  totalBytes: number;
}

// Uploads every pending item, reading byte ranges from disk; progress is persisted so an interrupted upload resumes
export async function uploadDraft(draft: Draft, onProgress: (state: UploadState) => void, signal?: AbortSignal): Promise<Draft> {
  const client = api();
  let current = { ...draft };
  if (!current.projectId) {
    const project = unwrap(await client.POST("/projects", { body: { name: current.projectName, subjectType: current.subjectType, description: null } }));
    current = { ...current, projectId: project.id };
    saveDraft(current);
  }
  if (!current.captureSessionId) {
    const videos = current.items.filter((item) => item.contentType.startsWith("video/")).length;
    const kind = videos === 0 ? "images" : videos === current.items.length ? "video" : "mixed";
    const capture = unwrap(await client.POST("/projects/{projectId}/captures", { params: { path: { projectId: current.projectId! } }, body: { kind, device: { source: "mobile" }, notes: null } }));
    current = { ...current, captureSessionId: capture.id };
    saveDraft(current);
  }
  const totalBytes = current.items.reduce((sum, item) => sum + item.sizeBytes, 0);
  let doneBytes = current.items.filter((item) => item.observationId).reduce((sum, item) => sum + item.sizeBytes, 0);
  for (let index = 0; index < current.items.length; index++) {
    const item = current.items[index];
    if (item.observationId) continue;
    const handle = new File(draftDir(current.id), item.name).open(FileMode.ReadOnly);
    try {
      const observation = await resumableUpload({
        client,
        baseUrl: apiBaseUrl(),
        accessToken: () => tokenStore.getAccessToken(),
        captureSessionId: current.captureSessionId!,
        filename: item.name,
        contentType: item.contentType,
        totalBytes: item.sizeBytes,
        existingUploadId: item.uploadId,
        sensorMetadata: { ...item.sensorMetadata, qualityHints: item.qualityHints },
        signal,
        readChunk: async (start, end) => {
          handle.offset = start;
          return handle.readBytes(end - start);
        },
        onProgress: (progress) => {
          if (current.items[index].uploadId !== progress.uploadId) {
            current.items[index] = { ...current.items[index], uploadId: progress.uploadId };
            saveDraft(current);
          }
          onProgress({ item: index + 1, items: current.items.length, sentBytes: doneBytes + progress.sentBytes, totalBytes });
        },
      });
      current.items[index] = { ...current.items[index], observationId: (observation as { id: string }).id };
      doneBytes += item.sizeBytes;
      saveDraft(current);
    } finally {
      handle.close();
    }
  }
  return current;
}
