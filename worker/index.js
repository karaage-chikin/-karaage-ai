const CHAT_MODEL = "@cf/zai-org/glm-4.7-flash";
const IMAGE_MODEL = "@cf/black-forest-labs/flux-1-schnell";
const SYSTEM_FALLBACK = "あなたはKaraage AI。日本語を中心に、正確で分かりやすく、親切に回答する個人用AIアシスタントです。";

function json(data, status, origin) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8", ...corsHeaders(origin), "Cache-Control": "no-store" }
  });
}
function corsHeaders(origin) {
  return {
    "Access-Control-Allow-Origin": origin || "null",
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
    "Vary": "Origin",
    "X-Content-Type-Options": "nosniff"
  };
}
async function digest(value) {
  const bytes = new TextEncoder().encode(value);
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  return new Uint8Array(hash);
}
async function sameSecret(a, b) {
  if (!a || !b) return false;
  const [left, right] = await Promise.all([digest(a), digest(b)]);
  let diff = 0;
  for (let i = 0; i < left.length; i++) diff |= left[i] ^ right[i];
  return diff === 0;
}
function validOrigin(request, env) {
  const origin = request.headers.get("Origin") || "";
  return Boolean(env.APP_ORIGIN && origin === env.APP_ORIGIN);
}
async function authorize(request, env) {
  if (!validOrigin(request, env)) return false;
  const header = request.headers.get("Authorization") || "";
  const token = header.startsWith("Bearer ") ? header.slice(7) : "";
  return sameSecret(token, env.APP_ACCESS_KEY);
}
async function readBody(request) {
  const length = Number(request.headers.get("Content-Length") || 0);
  if (length > 32000) throw new Error("Request body is too large");
  return request.json();
}

export default {
  async fetch(request, env) {
    const origin = request.headers.get("Origin") || "";
    if (request.method === "OPTIONS") {
      if (!validOrigin(request, env)) return new Response(null, { status: 403 });
      return new Response(null, { status: 204, headers: corsHeaders(origin) });
    }
    const url = new URL(request.url);
    if (request.method !== "POST" || !["/api/chat", "/api/image"].includes(url.pathname)) {
      return json({ error: "Not found" }, 404, origin);
    }
    if (!env.APP_ACCESS_KEY || !env.APP_ORIGIN || !env.AI) {
      return json({ error: "Worker setup is incomplete. Configure AI binding, APP_ACCESS_KEY and APP_ORIGIN." }, 503, origin);
    }
    if (!(await authorize(request, env))) return json({ error: "Access denied. Check the private access key and allowed origin." }, 401, origin);

    try {
      const body = await readBody(request);
      if (url.pathname === "/api/chat") {
        if (!Array.isArray(body.messages) || body.messages.length < 1 || body.messages.length > 24) {
          return json({ error: "messages must contain between 1 and 24 entries." }, 400, origin);
        }
        const messages = body.messages.map(item => {
          if (!item || !["user", "assistant"].includes(item.role) || typeof item.content !== "string") throw new Error("Invalid message format");
          return { role: item.role, content: item.content.slice(0, 12000) };
        });
        if (messages[messages.length - 1].role !== "user") return json({ error: "The last message must be from the user." }, 400, origin);
        const customPrompt = typeof body.systemPrompt === "string" ? body.systemPrompt.slice(0, 3000) : SYSTEM_FALLBACK;
        const stream = await env.AI.run(CHAT_MODEL, {
          messages: [{ role: "system", content: customPrompt || SYSTEM_FALLBACK }, ...messages],
          stream: true,
          max_tokens: 1800
        });
        return new Response(stream, {
          headers: {
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            ...corsHeaders(origin)
          }
        });
      }

      if (url.pathname === "/api/image") {
        const prompt = typeof body.prompt === "string" ? body.prompt.trim() : "";
        if (!prompt || prompt.length > 1800) return json({ error: "prompt must be between 1 and 1800 characters." }, 400, origin);
        const result = await env.AI.run(IMAGE_MODEL, { prompt: prompt.slice(0, 1800), steps: 4 });
        if (!result || typeof result.image !== "string") return json({ error: "The image model returned no image." }, 502, origin);
        return json({ image: result.image }, 200, origin);
      }
    } catch (error) {
      return json({ error: error instanceof Error ? error.message : "Unexpected AI service error" }, 500, origin);
    }
    return json({ error: "Not found" }, 404, origin);
  }
};
