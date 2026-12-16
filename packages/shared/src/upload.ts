import type { YorClient } from "./client";
import { unwrap } from "./client";

// Reads one chunk; web passes Blob.slice, mobile reads byte ranges from disk so large videos never sit in JS memory
export type ChunkReader = (start: number, end: number) => Promise<Blob | ArrayBuffer | Uint8Array>;

export interface UploadProgress {
  uploadId: string;
  sentBytes: number;
  totalBytes: number;
  part: number;
  parts: number;
}

export interface ResumableUploadOptions {
  client: YorClient;
  baseUrl: string;
  accessToken: () => string | null;
  captureSessionId: string;
  filename: string;
  contentType: string;
  totalBytes: number;
  readChunk: ChunkReader;
  existingUploadId?: string;
  sensorMetadata?: Record<string, unknown>;
  onProgress?: (progress: UploadProgress) => void;
  signal?: AbortSignal;
  maxRetries?: number;
}

// Chunked upload that can resume: pass existingUploadId to skip parts the server already has
export async function resumableUpload(options: ResumableUploadOptions) {
  const { client } = options;
  let upload = options.existingUploadId
    ? unwrap(await client.GET("/uploads/{uploadId}", { params: { path: { uploadId: options.existingUploadId } } }))
    : unwrap(
        await client.POST("/uploads", {
          body: {
            captureSessionId: options.captureSessionId,
            filename: options.filename,
            contentType: options.contentType,
            totalBytes: options.totalBytes,
            sensorMetadata: options.sensorMetadata ?? null,
          },
        }),
      );
  const parts = Math.ceil(options.totalBytes / upload.chunkBytes);
  const received = new Set(upload.receivedParts);
  let sentBytes = [...received].reduce((sum, part) => sum + Math.min(upload.chunkBytes, options.totalBytes - (part - 1) * upload.chunkBytes), 0);
  for (let part = 1; part <= parts; part++) {
    if (received.has(part)) continue;
    const start = (part - 1) * upload.chunkBytes;
    const end = Math.min(start + upload.chunkBytes, options.totalBytes);
    const body = await options.readChunk(start, end);
    for (let attempt = 0; ; attempt++) {
      if (options.signal?.aborted) throw new DOMException("upload aborted", "AbortError");
      try {
        const path = { uploadId: upload.id, partNumber: part };
        if (upload.directUpload) {
          // The part goes straight to object storage; the API then checks the stored size before counting it
          const { url } = unwrap(await client.POST("/uploads/{uploadId}/parts/{partNumber}/url", { params: { path } })) as { url: string };
          const stored = await fetch(url, { method: "PUT", body: body as BodyInit, signal: options.signal });
          if (!stored.ok) throw new Error(`part ${part} was refused by storage with ${stored.status}: ${await stored.text()}`);
          upload = unwrap(await client.POST("/uploads/{uploadId}/parts/{partNumber}/confirm", { params: { path } }));
        } else {
          const response = await fetch(`${options.baseUrl}/uploads/${upload.id}/parts/${part}`, {
            method: "PUT",
            headers: { Authorization: `Bearer ${options.accessToken()}`, "Content-Type": "application/octet-stream" },
            body: body as BodyInit,
            signal: options.signal,
          });
          if (!response.ok) throw new Error(`part ${part} failed with ${response.status}: ${await response.text()}`);
          upload = await response.json();
        }
        break;
      } catch (error) {
        if ((error as Error).name === "AbortError" || attempt >= (options.maxRetries ?? 4)) throw error;
        await new Promise((resolve) => setTimeout(resolve, 500 * 2 ** attempt));
      }
    }
    sentBytes += end - start;
    options.onProgress?.({ uploadId: upload.id, sentBytes, totalBytes: options.totalBytes, part, parts });
  }
  return unwrap(await client.POST("/uploads/{uploadId}/complete", { params: { path: { uploadId: upload.id } } }));
}
