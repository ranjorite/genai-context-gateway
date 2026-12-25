"""Minimal, self-contained HTML Chat UI served at GET / for the Context Gateway & LangGraph Agent."""

CHAT_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>GenAI Context Gateway — Chat UI</title>
  <style>
    :root { --bg: #0f172a; --panel: #1e293b; --border: #334155; --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e; }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); display: flex; height: 100vh; }
    aside { width: 320px; background: var(--panel); border-right: 1px solid var(--border); padding: 18px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; }
    main { flex: 1; display: flex; flex-direction: column; }
    header { padding: 14px 20px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; }
    #messages { flex: 1; padding: 20px; overflow-y: auto; display: flex; flex-direction: column; gap: 14px; }
    .msg { max-width: 82%; padding: 12px 16px; border-radius: 10px; line-height: 1.5; }
    .user { align-self: flex-end; background: #0369a1; }
    .bot { align-self: flex-start; background: var(--panel); border: 1px solid var(--border); }
    .meta { margin-top: 8px; font-size: 12px; color: var(--muted); border-top: 1px solid var(--border); padding-top: 6px; }
    .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; background: #0f172a; border: 1px solid var(--border); margin-right: 6px; color: var(--accent); }
    form { display: flex; gap: 10px; padding: 14px 20px; border-top: 1px solid var(--border); background: var(--panel); }
    input, select { width: 100%; padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border); background: var(--bg); color: var(--text); font-size: 13px; }
    label { font-size: 12px; color: var(--muted); display: block; margin-bottom: 4px; }
    button { padding: 9px 16px; border: none; border-radius: 6px; background: var(--accent); color: #0f172a; font-weight: 600; cursor: pointer; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .sample { font-size: 12px; background: var(--bg); border: 1px solid var(--border); color: var(--text); text-align: left; padding: 7px 10px; border-radius: 6px; cursor: pointer; }
  </style>
</head>
<body>
  <aside>
    <h3 style="margin:0;">Configuration</h3>
    <div>
      <label>Access Role (JWT ABAC)</label>
      <select id="role">
        <option value="admin-cli|local-admin-secret">admin-cli (All States)</option>
        <option value="co-analyst|co-analyst-secret">co-analyst (CO State Only)</option>
      </select>
    </div>
    <div>
      <label>LLM Provider</label>
      <select id="provider">
        <option value="mock">Local Mock LLM (No Key Needed)</option>
        <option value="openai_compatible">OpenAI / OpenAI-Compatible</option>
      </select>
    </div>
    <div id="openai-fields" style="display:none; flex-direction:column; gap:10px;">
      <div>
        <label>OpenAI API Key</label>
        <input id="apiKey" type="password" placeholder="sk-..." />
      </div>
      <div>
        <label>Base URL</label>
        <input id="baseUrl" type="text" value="https://api.openai.com/v1" />
      </div>
      <div>
        <label>Model</label>
        <input id="model" type="text" value="gpt-4o-mini" />
      </div>
    </div>
    <hr style="border-color:var(--border); width:100%;" />
    <label>Try Sample Questions:</label>
    <button type="button" class="sample" onclick="askSample(this.innerText)">What is the average billing amount by payer?</button>
    <button type="button" class="sample" onclick="askSample(this.innerText)">What do patient reviews say about Wallace-Hamilton hospital?</button>
    <button type="button" class="sample" onclick="askSample(this.innerText)">How many hospitals are in each state and what do patient reviews say about communication?</button>
    <button type="button" class="sample" onclick="askSample(this.innerText)">What is the current wait time at Wallace-Hamilton hospital?</button>
    <hr style="border-color:var(--border); width:100%;" />
    <button type="button" class="sample" onclick="showCompliance()" style="border-color:var(--accent); color:var(--accent);">Check OWASP / NIST Compliance &amp; Metrics</button>
  </aside>
  <main>
    <header>
      <strong>GenAI Context Gateway &amp; LangGraph Agent</strong>
      <a href="/docs" style="color:var(--accent); font-size:13px;">Swagger API Docs &rarr;</a>
    </header>
    <div id="messages">
      <div class="msg bot">Ask a question about the healthcare dataset (hospitals, payers, visits, or patient reviews). Pick your role and LLM provider on the left.</div>
    </div>
    <form id="chatForm">
      <input id="queryInput" type="text" placeholder="Ask anything..." required />
      <button id="sendBtn" type="submit">Send</button>
    </form>
  </main>
  <script>
    const providerEl = document.getElementById("provider");
    const openaiFields = document.getElementById("openai-fields");
    providerEl.addEventListener("change", () => {
      openaiFields.style.display = providerEl.value === "openai_compatible" ? "flex" : "none";
    });

    function askSample(text) {
      document.getElementById("queryInput").value = text;
      document.getElementById("chatForm").requestSubmit();
    }

    async function showCompliance() {
      const [client_id, client_secret] = document.getElementById("role").value.split("|");
      const tokRes = await fetch("/auth/token", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ client_id, client_secret })
      });
      const tokData = await tokRes.json();
      const headers = { "Authorization": "Bearer " + tokData.access_token };
      const [compRes, metRes] = await Promise.all([
        fetch("/v1/compliance/report", { headers }),
        fetch("/v1/metrics", { headers })
      ]);
      const comp = await compRes.json();
      const met = await metRes.json();
      addMsg(
        `<strong>OWASP &amp; NIST AI RMF Posture (${comp.actor})</strong><br/>
         Frameworks: ${(comp.frameworks || []).join(", ")}<br/>
         Telemetry: ${met.telemetry.total_events} events | avg latency ${met.telemetry.avg_latency_ms} ms | avg groundedness ${met.telemetry.avg_groundedness_score}`,
        "bot"
      );
    }

    function addMsg(html, cls) {
      const div = document.createElement("div");
      div.className = "msg " + cls;
      div.innerHTML = html;
      const box = document.getElementById("messages");
      box.appendChild(div);
      box.scrollTop = box.scrollHeight;
    }

    document.getElementById("chatForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const q = document.getElementById("queryInput").value.trim();
      if (!q) return;
      document.getElementById("queryInput").value = "";
      addMsg(q.replace(/</g, "&lt;"), "user");

      const [client_id, client_secret] = document.getElementById("role").value.split("|");
      const sendBtn = document.getElementById("sendBtn");
      sendBtn.disabled = true;

      try {
        const tokRes = await fetch("/auth/token", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ client_id, client_secret })
        });
        const tokData = await tokRes.json();
        if (!tokRes.ok) throw new Error(tokData.detail || "Auth failed");

        const payload = {
          query: q,
          llm_provider: providerEl.value,
          llm_api_key: document.getElementById("apiKey").value || null,
          llm_base_url: document.getElementById("baseUrl").value || null,
          llm_model: document.getElementById("model").value || null
        };

        const askRes = await fetch("/v1/agent/ask", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + tokData.access_token
          },
          body: JSON.stringify(payload)
        });
        const data = await askRes.json();
        if (!askRes.ok) throw new Error(data.detail || "Request failed");

        const citeHtml = (data.citations || []).slice(0, 3).map(c =>
          c.type === "sql"
            ? `SQL(${(c.source_tables || []).join(",")}) [${c.policy_applied}]`
            : c.type === "tool"
              ? `Tool(${c.tool}: ${c.hospital || "best"}) [${c.policy_applied}]`
              : `${c.chunk_id} (${c.source})`
        ).join("<br/>");

        const unsupportedHtml = (data.unsupported_claims && data.unsupported_claims.length)
          ? `<div style="margin-top:4px; color:#f87171;"><strong>Unsupported Claims:</strong> ${data.unsupported_claims.length}</div>`
          : "";

        addMsg(
          `<div>${(data.answer || "").replace(/</g, "&lt;")}</div>
           <div class="meta">
             <span class="badge">intent: ${data.intent}</span>
             <span class="badge">groundedness: ${data.groundedness_score}</span>
             <span class="badge">faithfulness: ${data.claim_faithfulness}</span>
             <span class="badge">relevance: ${data.answer_relevance}</span>
             <span class="badge">guardrail: ${data.guardrail_passed}</span>
             ${unsupportedHtml}
             <div style="margin-top:6px;"><strong>Provenance:</strong><br/>${citeHtml || "None"}</div>
           </div>`,
          "bot"
        );
      } catch (err) {
        addMsg("Error: " + err.message, "bot");
      } finally {
        sendBtn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""
