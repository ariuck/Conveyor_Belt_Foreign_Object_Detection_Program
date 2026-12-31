/* SCR-04 검사 이력 · 상세 (I-02, I-03) */
let detailSeq = 0;   // 빠르게 여러 줄을 누르면 마지막에 누른 검사만 보여 준다

async function loadEventDetail(eventId) {
  const panel = document.getElementById("event-detail-panel");
  const msg = document.getElementById("history-message");
  const seq = ++detailSeq;
  panel.replaceChildren(mutedText("상세 불러오는 중..."));
  try {
    const ev = await apiFetch(`/api/v1/events/${encodeURIComponent(eventId)}/`);
    if (seq !== detailSeq) return;
    panel.textContent = "";
    const dec = ev.effective_decision || ev.decision;

    panel.append(verdictBlock(dec), eventPhoto(ev), factList([
      ["촬영시각", formatKst(ev.captured_at)],
      ["장치 / 라인", `${ev.device_id} (${ev.line_name})`],
      ["결과 ID", ev.event_id],
      ["이미지", ev.input_ref || "-"],
      ["모델 / 기준", `${ev.ai_model || "-"} / ${ev.decision_rule_version || "-"}`],
      ["판정 사유", (ev.reasons || []).join(", ") || "-"],
      ["최종 확정", ev.final_decision ? `${ev.final_decision} (${ev.review_reason || "-"})` : "-"],
      ["NG 조치", { REMOVED: "제거", REINSERTED: "재투입" }[ev.action_type] || ev.action_type || "-"],
    ]));

    const title = document.createElement("h2");
    title.className = "section";
    title.textContent = "찾은 이물 목록";
    panel.appendChild(title);
    const ul = document.createElement("ul");
    ul.className = "found";
    const dets = ev.detections || [];
    if (!dets.length) {
      const li = document.createElement("li");
      li.className = "none";
      li.textContent = "검출된 이물 없음";
      ul.appendChild(li);
    } else {
      dets.forEach((d) => {
        const li = foundItem(d);
        li.title = `bbox ${(d.bbox || []).map((v) => v.toFixed(2)).join(", ")}`;
        ul.appendChild(li);
      });
    }
    panel.appendChild(ul);
  } catch (err) {
    if (seq !== detailSeq) return;
    panel.replaceChildren(mutedText("검사 기록 없음"));
    setMsg(msg, err.message);
  }
}

const HISTORY_PAGE_SIZE = 20;
// 지금 표에 보이는 목록의 조건 · 쪽. 이전/다음은 (조회를 안 누른) 화면 입력값이 아니라 이 조건으로 넘긴다
let historyState = { filters: {}, page: 1, pages: 1, count: 0 };

const FILTER_INPUTS = {
  from: "filter-from", to: "filter-to", shift: "filter-shift", line: "filter-line", decision: "filter-decision",
};
// 대시보드 그래프에서 넘어온 조건 { basis, device, class_id }. 화면에 입력 칸이 없어 안내 줄에 적고, 뺄 수 있게 한다
let linkedFilters = {};

function readHistoryFilters() {
  const typed = Object.entries(FILTER_INPUTS).map(([key, id]) => [key, document.getElementById(id).value.trim()]);
  return { ...Object.fromEntries(typed), ...linkedFilters };
}

// 주소에 적힌 조건(대시보드에서 넘어온 경우)을 입력 칸에 채운다
function restoreFiltersFromUrl() {
  const params = new URLSearchParams(window.location.search);
  Object.entries(FILTER_INPUTS).forEach(([key, id]) => {
    if (params.has(key)) document.getElementById(id).value = params.get(key);
  });
  linkedFilters = Object.fromEntries(["basis", "device", "class_id"].filter((key) => params.get(key)).map((key) => [key, params.get(key)]));
}

function renderLinkedFilter(items) {
  const { basis, device, class_id: classId } = linkedFilters;
  document.getElementById("linked-filter").hidden = !basis && !device && !classId;
  const found = items.flatMap((ev) => ev.detections || []).find((d) => String(d.class_id) === classId);
  document.getElementById("linked-filter-text").textContent = [
    "대시보드에서 고른 조건",
    ...(device ? [`장치 ${device}`] : []),
    ...(classId ? [`이물 ${found ? found.class_label_ko : `${classId}번`}`] : []),
    ...(basis ? ["관리자가 바꾸기 전 AI 판정 기준"] : []),
  ].join(" · ");
}

function renderHistoryPager(loading) {
  const { page, pages, count } = historyState;
  document.getElementById("history-page-info").textContent = count ? `${page} / ${pages} 쪽 · ${count}건` : "";
  document.getElementById("history-prev-btn").disabled = loading || page <= 1;
  document.getElementById("history-next-btn").disabled = loading || page >= pages;
}

// 촬영시각 → 교대 (KST 기준, 서버 shifts.py 와 같은 경계: 주간 08~16 · 야간 16~24 · 교대 외 00~08)
function shiftLabel(iso) {
  const hour = Number(new Date(iso).toLocaleString("en-US", { timeZone: "Asia/Seoul", hour: "2-digit", hourCycle: "h23" }));
  if (hour >= 8 && hour < 16) return "주간";
  return hour >= 16 ? "야간" : "교대 외";
}

async function loadHistory(filters, page) {
  const btn = document.getElementById("history-search-btn");
  const tbody = document.getElementById("history-table-body");
  const msg = document.getElementById("history-message");
  if (filters.from && filters.to && filters.from > filters.to) {
    setMsg(msg, "시작일이 종료일보다 늦음");
    return;
  }
  btn.disabled = true;
  renderHistoryPager(true);
  setMsg(msg, "");
  try {
    const params = new URLSearchParams();
    Object.entries(filters).forEach(([key, value]) => { if (value) params.set(key, value); });
    params.set("page", page);
    params.set("page_size", HISTORY_PAGE_SIZE);

    const res = await apiFetch(`/api/v1/events/?${params.toString()}`);
    const items = res.results || [];
    historyState = { filters, page, count: res.count, pages: Math.max(Math.ceil(res.count / HISTORY_PAGE_SIZE), 1) };
    tbody.textContent = "";
    renderLinkedFilter(items);

    if (!items.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7;
      td.className = "muted";
      td.textContent = "조회된 검사 이력 없음";
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    items.forEach((ev) => {
      const tr = document.createElement("tr");
      const effective = ev.effective_decision || ev.decision;
      const tdTime = document.createElement("td");
      tdTime.className = "nowrap";
      tdTime.textContent = formatKst(ev.captured_at);
      const tdShift = document.createElement("td");
      tdShift.textContent = shiftLabel(ev.captured_at);
      const tdDev = document.createElement("td");
      tdDev.textContent = `${ev.line_name} / ${ev.device_id}`;
      const tdDec = document.createElement("td");
      const sp = document.createElement("span");
      sp.className = `badge ${effective}`;
      sp.textContent = decisionText(effective);
      tdDec.appendChild(sp);
      const tdCount = document.createElement("td");
      tdCount.textContent = String((ev.detections || []).length);   // 상세 패널의 검출 목록과 같은 개수
      const tdConf = document.createElement("td");
      tdConf.textContent = ev.confidence != null ? ev.confidence.toFixed(2) : "-";
      const tdPhoto = document.createElement("td");
      tdPhoto.appendChild(smallPhoto(ev));

      tr.append(tdPhoto, tdDec, tdTime, tdShift, tdDev, tdCount, tdConf);
      clickableRow(tr, () => {
        tbody.querySelectorAll("tr").forEach((row) => row.classList.toggle("selected", row === tr));
        // 내용이 채워져 칸이 길어진 뒤에 내려가야 상세의 처음이 화면 맨 위에 온다
        loadEventDetail(ev.event_id).then(() => showDetailPanel(document.getElementById("history-detail")));
      });
      tbody.appendChild(tr);
    });
  } catch (err) {
    setMsg(msg, err.message);
  } finally {
    btn.disabled = false;
    renderHistoryPager(false);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const search = () => loadHistory(readHistoryFilters(), 1);
  document.getElementById("history-search-btn").addEventListener("click", search);
  document.getElementById("history-prev-btn").addEventListener("click", () => loadHistory(historyState.filters, historyState.page - 1));
  document.getElementById("history-next-btn").addEventListener("click", () => loadHistory(historyState.filters, historyState.page + 1));
  // 하루만 볼 때 날짜를 두 번 고르지 않게, 시작일을 고르면 비었거나 앞선 종료일을 같은 날로 맞춘다
  const from = document.getElementById("filter-from");
  const to = document.getElementById("filter-to");
  from.addEventListener("change", () => { if (from.value && to.value < from.value) to.value = from.value; });
  document.getElementById("linked-filter-clear").addEventListener("click", () => {
    linkedFilters = {};
    search();
  });
  setupBackToList(document.getElementById("back-to-list-btn"), document.getElementById("history-table-body"));
  restoreFiltersFromUrl();
  search();
  const initialId = document.getElementById("event-detail-panel").dataset.initialEventId;
  if (initialId) loadEventDetail(initialId);
});
