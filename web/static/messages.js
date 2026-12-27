const messages = $("messages-container"),
  evidence = $("evidence"),
  drawer = $("evidence-dialog");
const compact = matchMedia("(max-width:960px)");
let active = null,
  tab = "sources",
  focusBack = null;

$("full-source").onclose = () => $("full-text").replaceChildren();
function closeEvidence() {
  $("evidence-body").replaceChildren();
  if (drawer.open) drawer.close();
  evidence.hidden = true;
  active = null;
  focusBack?.focus({ preventScroll: true });
  focusBack = null;
}
drawer.oncancel = (e) => {
  e.preventDefault();
  closeEvidence();
};
compact.onchange = closeEvidence;
$("close-panel").onclick = closeEvidence;
for (const id of ["traces", "sources"])
  $(id).onclick = () => inspect(active, id);

function inspect(message, view, trigger = null, index = null) {
  if (!message) return;
  if (compact.matches && !trigger && !drawer.open) return;
  if ($("chat").hidden) return;
  if (trigger) focusBack = trigger;
  active = message;
  tab = view;
  const body = $("evidence-body");
  body.replaceChildren();
  $("sources").classList.toggle("on", tab === "sources");
  $("traces").classList.toggle("on", tab === "traces");
  const citations = message.citations || [],
    traces = message.tool_traces || [];
  $("sources").textContent = "引用来源 · " + citations.length;
  if (tab === "traces") {
    const ms = (n) => (n == null ? "—" : n + " ms");
    body.append(
      node(
        "p",
        "首字 " + ms(message.ttft_ms) + " · 总耗时 " + ms(message.total_ms),
        "muted",
      ),
      node(
        "p",
        "Tokens " + (message.token_usage?.total_tokens ?? "—"),
        "muted",
      ),
      node("div", "", "rule"),
    );
    if (!traces.length) body.append(node("p", "暂无工具调用记录", "muted"));
    traces.forEach((trace, i) => {
      const step = node("div", null, "timeline");
      const args = node("details");
      args.append(
        node("summary", "调用参数"),
        node("pre", JSON.stringify(trace.arguments || {}, null, 2)),
      );
      step.append(
        node("strong", i + 1 + " · " + trace.tool_name),
        node(
          "p",
          "命中 " + trace.hit_count + " · " + ms(trace.latency_ms),
          "muted",
        ),
      );
      if (trace.top_rerank_score != null)
        step.append(node("p", "最高重排分 " + trace.top_rerank_score));
      if (trace.should_refuse)
        step.append(node("span", "证据不足 · 触发拒答", "fail"));
      step.append(args);
      body.append(step);
    });
  } else {
    if (!citations.length) body.append(node("p", "本轮暂无引用来源", "muted"));
    for (const cit of citations) {
      const card = node(
        "article",
        null,
        "box" + (cit.index === (index ?? citations[0].index) ? " sel" : ""),
      );
      card.append(
        node("strong", "[" + cit.index + "] " + cit.document_name, "label"),
        node(
          "p",
          [
            cit.section_title,
            cit.page_no ? "第 " + cit.page_no + " 页" : null,
            cit.rerank_score != null
              ? "重排分 " + Number(cit.rerank_score).toFixed(4)
              : null,
          ]
            .filter(Boolean)
            .join(" · "),
          "muted",
        ),
      );
      const excerpt = node("div", null, "excerpt");
      richText(excerpt, cit.parent_content || cit.snippet || "无原文");
      card.append(
        excerpt,
        button(
          "展开原文 ↗",
          () => {
            $("full-text").replaceChildren(
              node("strong", cit.document_name, "label"),
              excerpt.cloneNode(true),
            );
            $("full-source").showModal();
            $("full-source").scrollTop = 0;
          },
          "link outline",
        ),
      );
      body.append(card);
    }
  }
  if (compact.matches) {
    drawer.append(evidence);
    evidence.hidden = false;
    if (!drawer.open) drawer.showModal();
  } else {
    $("chat").append(evidence);
    evidence.hidden = false;
  }
  evidence.scrollTop = 0;
  if (index != null)
    body.querySelector(".sel")?.scrollIntoView({ block: "nearest" });
}

// Enhance only complete pipe tables. Keep malformed blocks and unknown references as text.
function richText(target, text, message = null) {
  const lines = text.split(/\r?\n/);
  function inline(el, line) {
    for (const part of line.split(/(\[\d+\])/g)) {
      const match = part.match(/^\[(\d+)\]$/);
      const cit =
        match && message?.citations?.find((c) => c.index === Number(match[1]));
      if (!cit) {
        el.append(part);
        continue;
      }
      const btn = button(
        part,
        (e) => inspect(message, "sources", e.currentTarget, cit.index),
        "cite",
      );
      btn.title = cit.document_name;
      el.append(btn);
    }
  }
  const pipe = (line) => /^\s*\|.+\|\s*$/.test(line);
  for (let i = 0; i < lines.length;) {
    if (!pipe(lines[i])) {
      inline(target, lines[i++] + (i < lines.length ? "\n" : ""));
      continue;
    }
    const start = i,
      rows = [];
    while (pipe(lines[i]))
      rows.push(
        lines[i++]
          .trim()
          .slice(1, -1)
          .split("|")
          .map((c) => c.trim()),
      );
    if (
      rows.length < 3 ||
      !rows.every((r) => r.length === rows[0].length) ||
      !rows[1].every((c) => /^:?-{3,}:?$/.test(c)) ||
      lines.slice(start, i).some((l) => l.includes("\\|"))
    ) {
      for (let j = start; j < i; j++)
        inline(target, lines[j] + (j + 1 < lines.length ? "\n" : ""));
      continue;
    }
    const wrap = node("div", null, "scroll"),
      table = node("table");
    rows.forEach((row, j) => {
      if (j === 1) return;
      const tr = node("tr");
      for (const value of row) {
        const cell = node(j ? "td" : "th");
        inline(cell, value);
        tr.append(cell);
      }
      table.append(tr);
    });
    wrap.append(table);
    target.append(wrap);
  }
}

function appendMessage(msg, pending = false) {
  if (msg.role === "user") {
    messages.append(node("div", msg.content, "question"));
    return;
  }
  const card = node("article"),
    body = node("div", null, "lead"),
    tools = node("div", null, "tools");
  card.append(node("div", "✦  Agentic RAG Hub", "label"), body, tools);
  messages.append(card);
  function finish() {
    body.replaceChildren();
    richText(body, msg.content, msg);
    const count = msg.citations?.length || 0;
    tools.replaceChildren(
      button(count ? count + " 条引用" : "无引用", (e) =>
        inspect(msg, "sources", e.currentTarget),
      ),
      button("检索过程 · " + (msg.tool_traces?.length || 0), (e) =>
        inspect(msg, "traces", e.currentTarget),
      ),
    );
    if (msg.should_refuse || msg.tool_traces?.some((t) => t.should_refuse))
      tools.append(node("span", "工具触发拒答", "fail"));
    if (msg.total_ms != null) tools.append(node("small", msg.total_ms + " ms"));
    tools.append(
      button(
        "复制回答",
        async (e) => {
          const btn = e.currentTarget;
          try {
            await navigator.clipboard.writeText(msg.content);
            btn.textContent = "已复制";
          } catch {
            btn.textContent = "请手动复制";
          }
        },
        "",
      ),
    );
  }
  if (!pending) finish();
  return { body, tools, finish };
}

async function streamAnswer(text) {
  const msg = { content: "", citations: [], tool_traces: [] };
  const { body, tools, finish } = appendMessage(msg, true);
  const status = $("chat-status");
  messages.scrollTop = messages.scrollHeight;
  try {
    const response = await fetch(
      "/api/chat/stream",
      post({ kb_id: Number(kb.value), session_id: sessionId, message: text }),
    );
    if (!response.ok || !response.body)
      throw new Error(
        (await response.json().catch(() => ({}))).detail || "连接失败",
      );
    const reader = response.body.getReader(),
      decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) throw new Error("连接已断开");
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop();
      for (const frame of frames) {
        const event = frame.match(/^event:\s*(\w+)/m)?.[1];
        if (!event) continue;
        const data = JSON.parse(
          [...frame.matchAll(/^data: *(.*)$/gm)].map((m) => m[1]).join("\n"),
        );
        const follow = $("latest").hidden;
        if (event === "error") throw new Error(data.error || "生成失败");
        if (event === "trace") {
          msg.tool_traces.push(data);
          status.textContent = "工具调用 · " + data.tool_name;
          if (!active || (active === msg && tab === "traces"))
            inspect(msg, "traces");
        }
        if (event === "citations") {
          msg.citations = data.citations || [];
          if (msg.citations.length && (!active || active === msg))
            inspect(msg, "sources");
          status.textContent = "已收到 " + msg.citations.length + " 条引用";
        }
        if (event === "delta") {
          status.textContent = "正在生成回答…";
          msg.content += data.delta || "";
          body.append(data.delta || "");
        }
        if (event === "done") {
          Object.assign(msg, {
            ttft_ms: data.ttft_ms,
            total_ms: data.total_ms,
            token_usage: data.token_usage,
            should_refuse: data.should_refuse,
          });
          finish();
          if (active === msg && tab === "traces") inspect(msg, tab);
          if (follow) messages.scrollTop = messages.scrollHeight;
          return data.session_id;
        }
        if (follow) messages.scrollTop = messages.scrollHeight;
      }
    }
  } catch (err) {
    finish();
    tools.append(
      node("span", "回答未完成 · " + err.message, "fail"),
      button("重新编辑", () => fill(text)),
    );
    messages.scrollTop = messages.scrollHeight;
  }
}
