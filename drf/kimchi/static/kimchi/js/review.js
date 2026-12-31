/* SCR-08 판정 검토 (R-01, R-02, R-03 — 관리자 전용) */
let activeTab = "unknown";
let queueItems = [];
let selectedItem = null;

function renderDetail(item) {
  selectedItem = item;
  const panel = document.getElementById("review-detail-panel");
  const unkBox = document.getElementById("review-unknown-actions");
  const failBox = document.getElementById("review-failed-actions");
  const facts = document.getElementById("review-detail-facts");
  panel.textContent = "";
  facts.textContent = "";

  if (!item) {
    panel.appendChild(mutedText("선택한 항목 없음"));
    unkBox.style.display = "none";
    failBox.style.display = "none";
    return;
  }

  if (activeTab === "unknown") {
    unkBox.style.display = "block";
    failBox.style.display = "none";
    // 사유와 사진을 보고 바로 정할 수 있게 확정 버튼을 사진 바로 아래에 두고, 나머지 정보는 그 뒤에 둔다
    panel.append(verdictBlock(item.decision), factList([
      ["사유", (item.reasons || []).join(", ") || "-"],
    ]), eventPhoto(item));
    facts.appendChild(factList([
      ["확신도", item.confidence != null ? item.confidence.toFixed(2) : "-"],
      ["촬영시각", formatKst(item.captured_at)],
      ["장치 / 라인", `${item.device_id} (${item.line_name})`],
      ["결과 ID", item.event_id],
      ["이미지", item.input_ref || "-"],
    ]));
  } else {
    unkBox.style.display = "none";
    failBox.style.display = "block";
    panel.append(verdictBlock("작업 실패"), factList([
      ["오류 메시지", item.error_message || "-"],
      ["발생시각", formatKst(item.created_at)],
      ["장치 / 라인", `${item.device_id} (${item.line_name})`],
      ["작업 ID", item.id],
      ["이미지", item.input_ref || "-"],
    ]));
    panel.querySelector(".verdict span").remove();
  }
}

async function loadQueue(type, preserveMsg = false) {
  activeTab = type;
  const msg = document.getElementById("review-message");
  const list = document.getElementById("review-queue-list");
  ["unknown", "failed"].forEach((name) => {
    const tab = document.getElementById(`tab-${name}`);
    tab.classList.toggle("primary", type === name);
    tab.setAttribute("aria-pressed", String(type === name));
  });
  if (!preserveMsg) setMsg(msg, "");
  renderDetail(null);

  try {
    const res = await apiFetch(`/api/v1/review/?type=${type}`);
    queueItems = res.results || [];
    list.textContent = "";

    if (!queueItems.length) {
      const li = document.createElement("li");
      li.className = "muted";
      li.textContent = "검토 대기 항목 없음";
      list.appendChild(li);
      return;
    }

    queueItems.forEach((item, index) => {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      const reason = document.createElement("strong");
      const where = document.createElement("span");
      btn.type = "button";
      where.className = "muted";
      reason.textContent = type === "unknown"
        ? (item.reasons || []).join(", ") || "사유 없음"
        : item.error_message || "FAILED";
      where.textContent = `${item.device_id} · ${formatKst(type === "unknown" ? item.captured_at : item.created_at)}`;
      const text = document.createElement("span");
      text.append(reason, where);
      if (type === "unknown") btn.appendChild(smallPhoto(item));   // 실패 작업은 검사 결과가 없어 사진 조회(I-07)를 할 수 없다
      btn.appendChild(text);
      li.appendChild(btn);
      const open = () => {
        list.querySelectorAll("li").forEach((el) => el.classList.toggle("selected", el === li));
        renderDetail(item);
      };
      btn.addEventListener("click", () => {
        open();
        showDetailPanel(document.getElementById("review-detail"));
      });
      list.appendChild(li);
      if (index === 0) open();   // 가장 오래된 항목부터 바로 처리할 수 있게 연다
    });
  } catch (err) {
    setMsg(msg, err.message);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const msg = document.getElementById("review-message");
  document.getElementById("tab-unknown").addEventListener("click", () => loadQueue("unknown"));
  document.getElementById("tab-failed").addEventListener("click", () => loadQueue("failed"));

  async function confirmDecision(finalDecision, btn) {
    if (!selectedItem) return;
    const reason = document.getElementById("review-reason-input").value.trim();
    if (!reason) {
      setMsg(msg, "정정 사유 입력 필요");
      return;
    }
    btn.disabled = true;
    setMsg(msg, "");
    try {
      await apiFetch(`/api/v1/events/${selectedItem.id}/review/`, {
        method: "POST",
        body: JSON.stringify({ final_decision: finalDecision, review_reason: reason }),
      });
      document.getElementById("review-reason-input").value = "";
      setMsg(msg, `${finalDecision} 최종 확정`, true);
      await loadQueue("unknown", true);
    } catch (err) {
      setMsg(msg, err.message);
      // 다른 관리자가 먼저 검토한 건(409) — 목록을 새로 불러와 이미 끝난 항목을 치운다 (메시지는 유지)
      if (err.code === "ALREADY_REVIEWED") await loadQueue("unknown", true);
    } finally {
      btn.disabled = false;
    }
  }

  document.getElementById("confirm-ok-btn").addEventListener("click", (e) => confirmDecision("OK", e.currentTarget));
  document.getElementById("confirm-ng-btn").addEventListener("click", (e) => confirmDecision("NG", e.currentTarget));

  document.getElementById("retry-job-btn").addEventListener("click", async (e) => {
    if (!selectedItem) return;
    const btn = e.currentTarget;
    btn.disabled = true;
    setMsg(msg, "");
    try {
      await apiFetch(`/api/v1/jobs/${selectedItem.id}/retry/`, { method: "POST" });
      setMsg(msg, "실패 작업 재시도 요청 완료", true);
      await loadQueue("failed", true);
    } catch (err) {
      setMsg(msg, err.message);
    } finally {
      btn.disabled = false;
    }
  });

  setupBackToList(document.getElementById("back-to-list-btn"), document.getElementById("review-queue-list"));
  const initialTab = new URLSearchParams(window.location.search).get("tab") === "failed" ? "failed" : "unknown";
  loadQueue(initialTab);
});
