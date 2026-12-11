export interface JobEvent {
  id: number;
  type: string;
  data: Record<string, unknown>;
}

// Streams Server-Sent Events over fetch (EventSource cannot send Authorization headers)
export async function streamJobEvents(baseUrl: string, jobId: string, accessToken: string, onEvent: (event: JobEvent) => void, signal?: AbortSignal, after = 0): Promise<void> {
  const response = await fetch(`${baseUrl}/reconstructions/${jobId}/events?after=${after}`, {
    headers: { Authorization: `Bearer ${accessToken}`, Accept: "text/event-stream" },
    signal,
  });
  if (!response.ok || !response.body) throw new Error(`event stream failed: ${response.status}`);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    buffer += decoder.decode(value, { stream: true });
    let boundary: number;
    while ((boundary = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      let id = 0;
      let type = "message";
      const dataLines: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("id: ")) id = Number(line.slice(4));
        else if (line.startsWith("event: ")) type = line.slice(7);
        else if (line.startsWith("data: ")) dataLines.push(line.slice(6));
      }
      if (dataLines.length) onEvent({ id, type, data: JSON.parse(dataLines.join("\n")) });
      if (type === "end") return;
    }
  }
}
