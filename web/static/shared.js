"use strict";
const $ = (id) => document.getElementById(id);
const kb = $("kb-select");
function node(tag, text, cls = "") {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  el.className = cls;
  return el;
}
function button(text, action, cls = "outline") {
  const el = node("button", text, cls);
  el.type = "button";
  el.onclick = action;
  return el;
}
async function apiJson(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => null);
  if (!response.ok || data === null) {
    const detail = data?.detail;
    throw new Error(
      Array.isArray(detail)
        ? detail.map((i) => i.msg).join(" · ")
        : detail || "请求失败 (" + response.status + ")",
    );
  }
  return data;
}
function post(data) {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  };
}
function feedback(el, text = "", failed = false) {
  el.textContent = text;
  el.className = failed ? "notice fail" : "notice ok";
  el.hidden = !text;
}
function navigate(index) {
  for (let i = 0; i < 3; i++) {
    const link = $("nav-" + i);
    link.classList.toggle("on", i === index);
    if (i === index) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
    const url = new URL(link.href);
    if (kb.value) url.searchParams.set("kb_id", kb.value);
    link.href = url;
  }
}
async function populate(
  preferred = Number(new URL(location.href).searchParams.get("kb_id")),
) {
  const list = await apiJson("/api/kbs");
  kb.replaceChildren();
  for (const item of list) {
    const option = new Option(item.name, item.id);
    option.dataset.slug = item.slug;
    option.title = item.slug + " · " + item.document_count + " 篇";
    kb.add(option);
  }
  if (!list.length) kb.add(new Option("暂无知识库", ""));
  if (list.some((k) => k.id === preferred)) kb.value = preferred;
}
function rememberKb() {
  const url = new URL(location.href);
  if (kb.value) url.searchParams.set("kb_id", kb.value);
  history.replaceState(null, "", url);
}
