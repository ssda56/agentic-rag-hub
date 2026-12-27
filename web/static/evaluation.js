const specs = [
  {
    label: "Recall@5 (mean)",
    threshold: ">= 0.85",
    key: "recall_at_5",
    field: "mean",
    check: "recall_at_5",
    digits: 4,
    higherBetter: true,
  },
  {
    label: "MRR (mean)",
    threshold: ">= 0.75",
    key: "mrr",
    field: "mean",
    check: "mrr",
    digits: 4,
    higherBetter: true,
  },
  {
    label: "Faithfulness (mean)",
    threshold: ">= 0.90",
    key: "faithfulness",
    field: "mean",
    check: "faithfulness_mean",
    digits: 4,
    higherBetter: true,
  },
  {
    label: "Faithfulness (min)",
    threshold: ">= 0.60",
    key: "faithfulness",
    field: "min",
    check: "faithfulness_min",
    digits: 4,
    higherBetter: true,
  },
  {
    label: "Answer Relevance (mean)",
    threshold: ">= 0.85",
    key: "answer_relevance",
    field: "mean",
    check: "answer_relevance",
    digits: 4,
    higherBetter: true,
  },
  {
    label: "Answer Relevance (min)",
    threshold: "监控",
    key: "answer_relevance",
    field: "min",
    check: null,
    digits: 4,
    higherBetter: true,
  },
  {
    label: "Refusal Accuracy (mean)",
    threshold: "监控",
    key: "refusal_accuracy",
    field: "mean",
    check: null,
    digits: 4,
    higherBetter: true,
  },
  {
    label: "TTFT P95 (ms)",
    threshold: "监控",
    key: "ttft_ms",
    field: "p95",
    check: null,
    digits: 1,
    higherBetter: false,
  },
  {
    label: "Latency P95 (ms)",
    threshold: "监控",
    key: "latency_ms",
    field: "p95",
    check: null,
    digits: 1,
    higherBetter: false,
  },
];
const a = $("compare-a"),
  b = $("compare-b"),
  notice = $("feedback"),
  runButton = $("run-eval-btn");
let rows = [],
  experiments = [],
  comparable = false;
const fmt = (v, d = 4) => (v == null ? "—" : Number(v).toFixed(d));
const endpoint = () => "/api/kbs/" + kb.value + "/eval/";
function gate(pass) {
  return pass == null
    ? node("span", "—")
    : node("span", pass ? "通过" : "未通过", pass ? "ok" : "fail");
}
async function task(fn) {
  const controls = [
    kb,
    a,
    b,
    $("refresh-btn"),
    runButton,
    $("strategy-select"),
  ];
  controls.forEach((el) => (el.disabled = true));
  feedback(notice);
  try {
    await fn();
  } catch (err) {
    feedback(notice, err.message, true);
  } finally {
    controls.forEach((el) => (el.disabled = false));
    runButton.disabled = !kb.value;
    b.disabled = b.options.length < 2;
  }
}
async function refresh(preferred = null) {
  rememberKb();
  navigate(2);
  $("report").hidden = true;
  $("count").textContent = "读取实验记录…";
  if (!kb.value) {
    $("count").textContent = "请先在问答工作台创建知识库";
    return;
  }
  const [cases, runs] = await Promise.all([
    apiJson(endpoint() + "cases"),
    apiJson(endpoint() + "runs"),
  ]);
  $("count").textContent =
    cases.length +
    " 道用例 · " +
    runs.length +
    " 次实验" +
    (!runs.length ? " · 导入 v1 用例后，选择策略运行评测" : "");
  if (!runs.length) return;
  for (const select of [a, b]) {
    select.replaceChildren();
    for (const run of runs)
      select.add(
        new Option(
          "#" +
            run.id +
            " " +
            run.strategy_name +
            " · " +
            (run.gate_passed ? "通过" : "未通过"),
          run.id,
        ),
      );
  }
  const first =
    runs.find((r) => r.strategy_name === "dense_only") || runs[1] || runs[0];
  a.value = first.id;
  if (runs.length === 1) b.replaceChildren(new Option("暂无对照实验", ""));
  else {
    const second =
      runs.find((r) => r.id === preferred) ||
      runs.find((r) => r.strategy_name === "hybrid_rerank") ||
      runs[0];
    b.value = second.id;
    if (a.value === b.value) a.value = runs.find((r) => r.id !== second.id).id;
  }
  $("report").hidden = false;
  await compare();
}
async function compare() {
  $("summary").replaceChildren();
  $("metrics").replaceChildren();
  $("results").replaceChildren();
  rows = [];
  experiments = [];
  $("case-count").textContent = "加载逐题数据…";
  feedback($("warning"));
  const ids = [a.value, b.value].filter(Boolean);
  $("head-a").textContent = "A · #" + a.value;
  $("head-b").hidden = $("delta").hidden = !b.value;
  $("head-b").textContent = "B · #" + b.value;
  experiments = await Promise.all(
    ids.map((id) => apiJson("/api/eval/runs/" + id + "?kb_id=" + kb.value)),
  );
  const [left, right] = experiments;
  const byId = new Map(right?.case_results.map((item) => [item.case_id, item]));
  for (const item of left.case_results) {
    const other = byId.get(item.case_id);
    if (
      other &&
      item.question === other.question &&
      item.should_refuse === other.should_refuse &&
      item.expected_answer === other.expected_answer &&
      JSON.stringify(item.expected_doc_ids) ===
        JSON.stringify(other.expected_doc_ids)
    ) {
      rows.push([item, other]);
      byId.delete(item.case_id);
    } else rows.push([item, null]);
  }
  for (const other of byId.values()) rows.push([null, other]);
  comparable =
    right &&
    rows.length > 0 &&
    rows.every((pair) => pair.every(Boolean)) &&
    left.strategy_config.dataset_version ===
      right.strategy_config.dataset_version;
  if (right && !comparable)
    feedback(
      $("warning"),
      "题集或版本不一致，整体指标不可直接比较。未匹配的题目已单列。",
      true,
    );
  for (const label of ["样本 · 门禁", "应拒答题正确数", "P95 延迟"]) {
    const card = node("div", null, "box");
    card.append(node("small", label));
    experiments.forEach((run, i) => {
      const line = node("div", null, "row my-2");
      line.append(node("small", i ? "B" : "A"));
      const refusal = run.case_results.filter((c) => c.should_refuse);
      if (label.startsWith("样本"))
        line.append(
          node("strong", run.case_results.length + " 题"),
          gate(run.gate_passed),
        );
      else if (label.startsWith("应"))
        line.append(
          node(
            "strong",
            refusal.length &&
              refusal.every((c) => typeof c.refusal_correct === "boolean")
              ? refusal.filter((c) => c.refusal_correct).length +
                  " / " +
                  refusal.length
              : "—",
          ),
        );
      else
        line.append(
          node(
            "strong",
            fmt(run.metrics_summary.metrics.latency_ms?.p95, 1) + " ms",
          ),
        );
      card.append(line);
    });
    $("summary").append(card);
  }
  for (const s of specs) {
    const tr = node("tr");
    tr.append(node("td", s.label), node("td", s.threshold));
    const values = experiments.map((run) => {
      const val = run.metrics_summary.metrics[s.key]?.[s.field];
      const cell = node("td", fmt(val, s.digits) + " ");
      if (s.check) cell.append(gate(run.metrics_summary.checks?.[s.check]));
      tr.append(cell);
      return val;
    });
    if (right) {
      const delta = node("td", "—");
      if (comparable && values.every((v) => v != null)) {
        const change = values[1] - values[0];

        delta.textContent = (change > 0 ? "+" : "") + fmt(change, s.digits);
        if (change)
          delta.className =
            change > 0 === s.higherBetter
              ? "text-emerald-700"
              : "text-orange-700";
      }
      tr.append(delta);
    }
    $("metrics").append(tr);
  }
  renderCases();
}
function renderCases() {
  const filter = $("filter").value;
  const dual = experiments.length === 2;
  const visible = rows.filter(([x, y]) => {
    if (filter === "refuse") return (x || y).should_refuse;
    if (filter === "low")
      return [x, y].some(
        (c) => c?.faithfulness != null && c.faithfulness < 0.6,
      );
    if (filter === "missing") return dual && (!x || !y);
    if (filter === "changed")
      return (
        x?.refusal_correct != null &&
        y?.refusal_correct != null &&
        x.refusal_correct !== y.refusal_correct
      );
    return true;
  });
  $("case-count").textContent =
    visible.length + " 条" + (dual ? " · 左值 A，右值 B" : "");
  $("results").replaceChildren();
  for (const pair of visible) {
    const item = pair[0] || pair[1];
    const tr = node("tr"),
      q = node("td");
    const title =
      (dual && pair.includes(null) ? (pair[0] ? "仅 A · " : "仅 B · ") : "") +
      (item.should_refuse ? "[应拒答] " : "") +
      item.question;
    q.append(button(title, () => showCase(pair), ""));
    tr.onclick = (e) => {
      if (!e.target.closest("button")) showCase(pair);
    };
    tr.append(node("td", "#" + item.case_id), q);
    for (const key of [
      "recall_at_5",
      "mrr",
      "faithfulness",
      "answer_relevance",
      "latency_ms",
    ]) {
      tr.append(
        node(
          "td",
          experiments
            .map((_, i) => fmt(pair[i]?.[key], key === "latency_ms" ? 0 : 2))
            .join(" / "),
        ),
      );
    }
    $("results").append(tr);
  }
}
function showCase(pair) {
  const detail = $("detail");
  detail.replaceChildren();
  detail.className = experiments.length === 2 ? "pair" : "";
  $("case-title").textContent = "单题复盘 · #" + (pair[0] || pair[1]).case_id;
  experiments.forEach((run, i) => {
    const item = pair[i],
      box = node("section", null, "box");
    detail.append(box);
    box.append(
      node(
        "h3",
        (i ? "B" : "A") + " · #" + run.id + " " + run.strategy_name,
        "label",
      ),
    );
    if (!item) {
      box.append(node("p", "没有匹配记录"));
      return;
    }
    const score = item.top_rerank_score,
      limit = run.strategy_config.refusal_threshold;
    box.append(
      node(
        "p",
        "首字 " +
          (item.ttft_ms ?? "—") +
          " ms · 总耗时 " +
          (item.latency_ms ?? "—") +
          " ms",
        "muted",
      ),
    );
    if (score != null) {
      box.append(
        node(
          "p",
          "重排分 " +
            fmt(score) +
            (limit != null ? " · 拒答阈值 " + limit : ""),
        ),
      );
      const bar = node(
        "div",
        null,
        "bar" + (limit != null && score >= limit ? " pass" : ""),
      );
      const fill = node("i");
      fill.style.width = Math.min(100, Math.max(0, score * 100)) + "%";
      bar.append(fill);
      if (limit != null) {
        const mark = node("b");
        mark.style.left = limit * 100 + "%";
        bar.append(mark);
      }
      box.append(bar);
    }
    if (item.refused != null)
      box.append(node("span", item.refused ? "检索拒答" : "检索放行", "badge"));
    if (item.refusal_correct != null)
      box.append(
        node(
          "span",
          item.refusal_correct ? "拒答正确" : "拒答错误",
          item.refusal_correct ? "ok" : "fail",
        ),
      );
    for (const [title, value] of [
      ["问题", item.question],
      ["召回文档", item.retrieved_docs?.join("、")],
      ["预期文档", item.expected_doc_ids?.join("、")],
      ["模型回答", item.model_answer],
      ["参考答案", item.expected_answer],
      [
        "忠实度 " + fmt(item.faithfulness) + " · 裁判理由",
        item.faithfulness_reason,
      ],
      [
        "回答相关性 " + fmt(item.answer_relevance) + " · 裁判理由",
        item.answer_relevance_reason,
      ],
    ])
      box.append(node("small", title), node("p", value || "—", "copy"));
  });
  $("case-dialog").showModal();
  $("case-dialog").scrollTop = 0;
}
$("close-case").onclick = () => $("case-dialog").close();
$("filter").onchange = renderCases;
kb.onchange = () => task(() => refresh());
$("refresh-btn").onclick = () =>
  task(async () => {
    await populate(Number(kb.value));
    await refresh();
  });
for (const select of [a, b])
  select.onchange = () =>
    task(async () => {
      const other = select === a ? b : a;
      if (other.value === select.value)
        other.value = [...other.options].find(
          (o) => o.value !== select.value,
        ).value;
      await compare();
    });
runButton.onclick = () =>
  task(async () => {
    const strategy = $("strategy-select").value;
    if (
      !confirm(
        "使用 " +
          strategy +
          " 运行当前库的 v1 全量评测？将调用模型，可能产生费用。",
      )
    )
      return;
    feedback(notice, "正在运行评测，请保持页面打开…");
    const result = await apiJson(
      endpoint() + "runs",
      post({ strategy_name: strategy, dataset_version: "v1" }),
    );
    await refresh(result.id);
    feedback(
      notice,
      "评测完成 · #" +
        result.id +
        (result.gate_passed ? " 门禁通过" : " 门禁未通过"),
    );
  });
navigate(2);
task(async () => {
  await populate();
  await refresh();
});
