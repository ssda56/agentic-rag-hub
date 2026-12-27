const input = $("chat-input"),
  error = $("kb-feedback"),
  hint = $("chat-status").textContent;
let sessionId = null,
  busy = false,
  docs = null,
  poll,
  revision = 0;
const path = () => "/api/kbs/" + kb.value;
const name = () => kb.selectedOptions[0]?.textContent || "";
function view() {
  const documents = location.hash === "#documents";
  $("chat").hidden = documents;
  $("documents").hidden = !documents;
  navigate(documents ? 1 : 0);
  document.title = (documents ? "文档管理" : "知识问答") + " · Agentic RAG Hub";
  if (documents) closeEvidence();
}
window.onhashchange = view;
for (const el of document.querySelectorAll("[data-close]"))
  el.onclick = () => el.closest("dialog").close();
$("toggle-kb-form").onclick = () => $("create-dialog").showModal();
$("history-btn").onclick = () => $("history-dialog").showModal();
function fill(text) {
  input.value = text;
  input.focus();
}
function welcome() {
  if (messages.childElementCount && !$("welcome")) return;
  const intro = node("div", null, "welcome");
  intro.id = "welcome";
  intro.append(
    document.querySelector(".mark").cloneNode(true),
    node("h1", "今天想了解什么？"),
  );
  if (!kb.value) {
    intro.append(
      node("p", "创建知识库，上传文档后即可开始问答。", "muted"),
      button("＋ 新建知识库", $("toggle-kb-form").onclick, "primary"),
    );
  } else if (!docs?.some((d) => d.status === "INDEXED")) {
    intro.append(
      node(
        "p",
        docs ? "当前知识库还没有可检索的文档。" : "正在获取文档状态…",
        "muted",
      ),
      button("前往文档管理", () => (location.hash = "documents"), "primary"),
    );
  } else {
    intro.append(
      node(
        "p",
        "基于「" + name() + "」提问，点击回答中的引用编号核对原文。",
        "muted",
      ),
    );
    const samples = node("div", null, "samples");
    if (kb.selectedOptions[0].dataset.slug === "oral-care-compliance-demo") {
      samples.append($("examples").content.cloneNode(true));
      for (const btn of samples.children)
        btn.onclick = () => fill(btn.dataset.sample);
    } else {
      for (const q of ["总结文档的主要内容", "对比不同文档的关键差异"])
        samples.append(button(q, () => fill(q)));
    }
    intro.append(samples);
  }
  messages.replaceChildren(intro);
}
function lock(flag) {
  busy = flag;
  for (const el of [
    kb,
    $("toggle-kb-form"),
    $("send-btn"),
    $("mobile-new"),
    $("new-session-btn"),
    ...document.querySelectorAll(".history"),
  ])
    el.disabled = flag;
}
async function action(fn) {
  if (busy) return;
  lock(true);
  feedback(error);
  try {
    await fn();
  } catch (e) {
    feedback(error, e.message, true);
  } finally {
    lock(false);
    $("chat-status").textContent = hint;
  }
}
function renderSessions(list) {
  for (const id of ["session-list", "mobile-list"]) {
    const box = $(id);
    box.replaceChildren();
    if (!list.length) box.append(node("p", "暂无会话", "muted"));
    for (const s of list) {
      const btn = button(
        s.title,
        () => action(() => selectSession(list, s.id)),
        "history" + (s.id === sessionId ? " sel" : ""),
      );
      btn.title = s.title;
      btn.disabled = busy;
      box.append(btn);
    }
  }
  $("chat-header-title").textContent =
    list.find((s) => s.id === sessionId)?.title || "新对话";
}
async function selectSession(list, id, go = true) {
  if (go) {
    $("history-dialog").close();
    location.hash = "";
  }
  closeEvidence();
  messages.replaceChildren();
  if (sessionId !== id) input.value = "";
  sessionId = id;
  renderSessions(list);
  if (id) {
    $("chat-status").textContent = "正在加载会话…";
    const history = await apiJson(
      "/api/sessions/" + id + "/messages?kb_id=" + kb.value,
    );
    for (const msg of history) appendMessage(msg);
    const last = history.at(-1);
    if (last?.citations?.length && !$("chat").hidden) inspect(last, "sources");
    messages.scrollTop = messages.scrollHeight;
  }
  welcome();
}
async function switchKb() {
  input.value = "";
  rememberKb();
  view();
  closeEvidence();
  docs = null;
  sessionId = null;
  renderSessions([]);
  messages.replaceChildren();
  $("upload-form").reset();
  feedback($("upload-feedback"));
  feedback($("doc-error"));
  renderDocs();
  clearTimeout(poll);
  if (!kb.value) return;
  refreshDocs();
  const list = await apiJson(path() + "/sessions");
  await selectSession(list, list[0]?.id ?? null, false);
}
$("new-session-btn").onclick = $("mobile-new").onclick = () =>
  action(async () => {
    $("history-dialog").close();
    if (!kb.value) return $("create-dialog").showModal();
    const created = await apiJson(
      path() + "/sessions",
      post({ title: "新对话" }),
    );
    await selectSession(await apiJson(path() + "/sessions"), created.id);
    input.focus();
  });
kb.onchange = () => action(switchKb);
$("new-kb-form").onsubmit = (e) => {
  e.preventDefault();
  const form = e.currentTarget;
  action(async () => {
    const save = form.querySelector("button");
    save.disabled = true;
    try {
      const created = await apiJson(
        "/api/kbs",
        post({
          slug: $("kb-slug-input").value.trim(),
          name: $("kb-name-input").value.trim(),
          description: $("kb-desc-input").value.trim(),
        }),
      );
      form.reset();
      $("create-dialog").close();
      await populate(created.id);
      await switchKb();
    } catch (err) {
      feedback(
        $("create-dialog").open ? $("create-feedback") : error,
        err.message,
        true,
      );
    } finally {
      save.disabled = false;
    }
  });
};
const labels = {
  UPLOADED: "已上传",
  PARSING: "解析中",
  CHUNKING: "切分中",
  EMBEDDING: "向量化中",
  INDEXED: "可检索",
  FAILED: "入库失败",
};
function renderDocs() {
  welcome();
  $("doc-kb").textContent = name();
  $("stats").replaceChildren();
  for (const [label, count] of [
    ["文档总数", docs?.length],
    ["可检索", docs?.filter((d) => d.status === "INDEXED").length],
    ["入库失败", docs?.filter((d) => d.status === "FAILED").length],
  ]) {
    const card = node("div", null, "box");
    card.append(node("small", label), node("div", count ?? "—", "number"));
    $("stats").append(card);
  }
  const box = $("doc-list");
  box.replaceChildren();
  if (!docs?.length)
    box.append(
      node(
        "p",
        !kb.value
          ? "请先新建知识库"
          : docs
            ? "尚未上传文档"
            : "正在获取文档列表…",
        "muted",
      ),
    );
  for (const doc of docs || []) {
    const row = node("div", null, "row space py-3 border-b border-slate-100");
    const file = node("div", null, "flex-1 min-w-0");
    file.append(
      node("strong", doc.filename),
      node("p", doc.doc_type + " · " + doc.page_count + " 页", "muted"),
    );
    if (doc.error_message)
      file.append(node("p", doc.error_message, "text-red-700"));
    const badge = node(
      "span",
      labels[doc.status] || doc.status,
      doc.status === "INDEXED"
        ? "ok"
        : doc.status === "FAILED"
          ? "fail"
          : "badge",
    );
    badge.title = doc.status;
    row.append(
      file,
      badge,
      button(
        "删除",
        () =>
          action(async () => {
            if (
              !confirm(
                "从「" +
                  name() +
                  "」删除「" +
                  doc.filename +
                  "」并清理向量索引？",
              )
            )
              return;
            await apiJson(path() + "/documents/" + doc.id, {
              method: "DELETE",
            });
            feedback($("upload-feedback"), "已删除 " + doc.filename);
            await refreshDocs();
          }),
        "text-red-700",
      ),
    );
    box.append(row);
  }
}
async function refreshDocs() {
  clearTimeout(poll);
  const version = ++revision,
    id = kb.value;
  if (!id || document.hidden) return;
  try {
    const list = await apiJson(path() + "/documents");
    if (version !== revision || kb.value !== id) return;
    docs = list;
    feedback($("doc-error"));
    renderDocs();
    if (
      !document.hidden &&
      docs.some((d) => !["FAILED", "INDEXED"].includes(d.status))
    )
      poll = setTimeout(refreshDocs, 3000);
  } catch (e) {
    if (version === revision && kb.value === id) {
      feedback($("doc-error"), e.message, true);
      if (!docs) {
        $("doc-list").textContent = "加载失败，请刷新";
        if ($("welcome"))
          $("welcome").querySelector("p").textContent =
            "文档状态加载失败，请在文档管理中刷新。";
      }
    }
  }
}
document.addEventListener("visibilitychange", refreshDocs);
$("refresh-docs-btn").onclick = refreshDocs;
$("upload-form").onsubmit = (e) => {
  e.preventDefault();
  action(async () => {
    if (!kb.value) return $("create-dialog").showModal();
    const data = new FormData();
    data.append("file", $("file-input").files[0]);
    data.append("doc_type", $("doc-type-select").value);
    $("upload-btn").disabled = true;
    feedback($("upload-feedback"), "正在上传…");
    try {
      const res = await apiJson(path() + "/documents", {
        method: "POST",
        body: data,
      });
      feedback(
        $("upload-feedback"),
        res.deduplicated
          ? "已去重 · 文档 #" + res.document_id + " · " + res.status
          : "已入队 · 文档 #" + res.document_id + " · 任务 " + res.job_id,
      );
      $("file-input").value = "";
      await refreshDocs();
    } catch (e) {
      feedback($("upload-feedback"), e.message, true);
    } finally {
      $("upload-btn").disabled = false;
    }
  });
};
messages.onscroll = () => {
  $("latest").hidden =
    messages.scrollHeight - messages.scrollTop - messages.clientHeight < 60;
};
$("latest").onclick = () => (messages.scrollTop = messages.scrollHeight);
$("chat-form").onsubmit = (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  action(async () => {
    if (!kb.value) return $("create-dialog").showModal();
    closeEvidence();
    $("welcome")?.remove();
    input.value = "";
    $("chat-status").textContent = "等待响应…";
    appendMessage({ role: "user", content: text });
    const id = await streamAnswer(text);
    if (id && sessionId !== id) {
      sessionId = id;
      renderSessions(await apiJson(path() + "/sessions"));
    }
  });
};
input.onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault();
    if (!busy) $("chat-form").requestSubmit();
  }
};
view();
action(async () => {
  await populate();
  await switchKb();
});
