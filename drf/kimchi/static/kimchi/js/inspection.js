/* SCR-03 메인 검사 (L-01~03, I-01~03, I-05~07, C-01~02) */
let devices = [];
let currentEvent = null;
let previewing = false;   // 검사하려고 고른 사진을 미리 보는 중
let photoView = null;   // 검사 사진 칸 (photo.js). 화면이 준비되면 만든다

function selectedDevice() {
  const sel = document.getElementById("device-select");
  return devices.find((d) => String(d.id) === sel.value);
}

function filePicked() {
  return document.getElementById("inspection-file").files.length > 0;
}

// 파일을 고르면 검사 전에 사진을 먼저 보여 준다. 이전 검사 결과가 새 사진의 결과로 보이지 않게 함께 비운다
function previewSelectedFile(file) {
  renderEventDetail(null);
  previewing = true;
  photoView.showFile(file);
}

/* ── 판정 띠 ──
 * 최근 검사 한 건을 한 칸으로 그린다. 왼쪽이 오래된 검사, 오른쪽 끝이 방금 한 검사.
 * 불량이 이어지는지, 한 번뿐인지를 표를 읽지 않고 알 수 있다. */
const ACTION_KO = { REMOVED: "제거", REINSERTED: "재투입" };

function renderStrip(events) {
  const strip = document.getElementById("recent-strip");
  const ordered = [...events].reverse();
  strip.replaceChildren(...ordered.map((ev) => {
    const dec = ev.effective_decision || ev.decision;
    const cell = document.createElement("button");
    cell.type = "button";
    cell.className = dec;
    cell.dataset.eventId = ev.event_id;
    cell.title = `${VERDICT_KO[dec] || dec} · ${ev.device_id} · ${formatKst(ev.captured_at)}`;
    cell.setAttribute("aria-label", cell.title);
    cell.addEventListener("click", () => renderEventDetail(ev));
    return cell;
  }));
  document.getElementById("strip-from").textContent = ordered.length ? formatKst(ordered[0].captured_at) : "";
  document.getElementById("strip-to").textContent = ordered.length > 1 ? formatKst(ordered[ordered.length - 1].captured_at) : "";
  markStrip(currentEvent);
}

// 위에 보이는 검사가 띠에서 어느 칸인지 표시한다
function markStrip(ev) {
  document.querySelectorAll("#recent-strip button").forEach((cell) =>
    cell.setAttribute("aria-pressed", String(Boolean(ev) && cell.dataset.eventId === ev.event_id)));
}

// 서버 사유 "IMAGE_BLURRY: 초점 흐림 (blur_score=34.7)" 에서 사람이 읽을 부분만 남긴다
function reasonText(reason) {
  return reason.replace(/^[A-Z0-9_]+:\s*/, "").replace(/\s*\([a-z_]+=[^)]*\)$/, "");
}

// 작업 ID: Worker · AI 서버 기록과 신호등 화면에서 같은 검사를 찾을 때 쓴다
function jobIdValue(jobId) {
  const box = document.createElement("span");
  box.className = "row";
  const code = document.createElement("code");
  code.textContent = String(jobId).slice(0, 8);
  code.title = jobId;
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "small";
  btn.textContent = "복사";
  btn.setAttribute("aria-label", "작업 ID 복사");
  btn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(jobId);
      btn.textContent = "복사 완료";
    } catch (_) {
      btn.textContent = "복사 실패";
    }
    setTimeout(() => { btn.textContent = "복사"; }, 1500);
  });
  box.append(code, btn);
  return box;
}

function renderEventDetail(ev) {
  currentEvent = ev;
  previewing = false;
  const card = document.getElementById("result-card");
  const list = document.getElementById("detection-list");
  const ngBar = document.getElementById("ng-action-bar");
  card.textContent = "";
  list.textContent = "";

  markStrip(ev);

  if (!ev) {
    const idle = verdictBlock("검사 대기 중");
    idle.className = "verdict idle";
    idle.querySelector("span").remove();
    card.appendChild(idle);
    const li = document.createElement("li");
    li.className = "none";
    li.textContent = "검출 내역 없음";
    list.appendChild(li);
    ngBar.style.display = "none";
    photoView.clear("검사 대기");
    return;
  }

  const dec = ev.effective_decision || ev.decision || "UNKNOWN";
  card.append(
    verdictBlock(dec),
    factList([
      ["촬영시각", formatKst(ev.captured_at)],
      ["결과 ID", ev.event_id],
      ...(ev.job_id ? [["작업 ID", jobIdValue(ev.job_id)]] : []),
      ...(dec === "UNKNOWN" && (ev.reasons || []).length ? [["보류 사유", ev.reasons.map(reasonText).join(", ")]] : []),
      ...(ev.action_type ? [["NG 조치", ACTION_KO[ev.action_type] || ev.action_type]] : []),
    ]),
  );

  ngBar.style.display = dec === "NG" ? "flex" : "none";

  const dets = ev.detections || [];
  if (!dets.length) {
    const li = document.createElement("li");
    li.className = "none";
    li.textContent = "검출된 이물 없음";
    list.appendChild(li);
  } else {
    list.append(...dets.map(foundItem));
  }
  photoView.showEvent(ev);
}

let newestEventId = null;   // 목록에서 가장 최근 검사. 다른 곳에서 한 검사가 새로 들어왔는지 견준다

function renderRecent(events, emptyText = "이 라인의 검사 기록 없음") {
  newestEventId = events.length ? events[0].event_id : null;
  const tbody = document.getElementById("recent-events-body");
  tbody.textContent = "";
  renderStrip(events);

  let ok = 0, ng = 0, unk = 0;
  events.forEach((ev) => {
    const d = ev.effective_decision || ev.decision;
    if (d === "OK") ok++;
    else if (d === "NG") ng++;
    else unk++;
  });
  document.getElementById("sum-total").textContent = String(events.length);
  document.getElementById("sum-ok").textContent = String(ok);
  document.getElementById("sum-ng").textContent = String(ng);
  document.getElementById("sum-unk").textContent = String(unk);
  document.getElementById("sum-rate").textContent = ok + ng > 0 ? `${((ng / (ok + ng)) * 100).toFixed(1)}%` : "-";

  if (!events.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 6;
    td.className = "muted";
    td.textContent = emptyText;
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  events.slice(0, 8).forEach((ev) => {
    const tr = document.createElement("tr");
    const dec = ev.effective_decision || ev.decision;
    const cols = [
      formatKst(ev.captured_at),
      ev.event_id,
      ev.device_id,
      dec,
      ev.confidence != null ? ev.confidence.toFixed(2) : "-",
      (ev.reasons || []).join(", ") || "-",
    ];
    cols.forEach((val, idx) => {
      const td = document.createElement("td");
      if (idx === 3) {
        const sp = document.createElement("span");
        sp.className = `badge ${dec}`;
        sp.textContent = decisionText(dec);
        td.appendChild(sp);
      } else {
        td.textContent = val;
        if (idx === 0) td.className = "nowrap";
      }
      tr.appendChild(td);
    });
    clickableRow(tr, () => renderEventDetail(ev));
    tbody.appendChild(tr);
  });
}

// 검사가 끝났을 때의 안내: 판정과 다음에 할 일
function setResultMsg(msg, ev) {
  const dec = ev.effective_decision || ev.decision;
  const found = (ev.detections || []).filter((d) => d.display_status === "NG").length;
  const next = {
    OK: "이물 없음",
    NG: `이물 ${found}개 발견, 제거 또는 재투입`,
    UNKNOWN: "관리자 판정 검토 필요",
  };
  setMsg(msg, `검사 완료: ${VERDICT_KO[dec] || dec} · ${next[dec] || ""}`, dec);
}

/* 202 접수 후 GET /api/v1/jobs/{id}/ (I-05)를 반복 조회해 상태를 표시한다. */
const JOB_POLL_INTERVAL_MS = 1000;
const JOB_POLL_TIMEOUT_MS = 60000;   // 이 시간 동안 끝나지 않으면 조회만 멈춘다 (작업은 서버에 남아 있음)
const JOB_STATUS_LABEL = { PENDING: "대기 중", RUNNING: "처리 중", SUCCESS: "완료", FAILED: "실패" };

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function pollJob(jobId, msg) {
  const started = Date.now();
  let lastStatus = "";
  while (Date.now() - started < JOB_POLL_TIMEOUT_MS) {
    const job = await apiFetch(`/api/v1/jobs/${jobId}/`);
    if (job.status !== lastStatus) {
      lastStatus = job.status;
      if (job.status === "PENDING" || job.status === "RUNNING") {
        setMsg(msg, `검사 ${JOB_STATUS_LABEL[job.status]}... (작업 ${String(jobId).slice(0, 8)})`, "info");
      }
    }
    if (job.status === "SUCCESS" || job.status === "FAILED") return job;
    await sleep(JOB_POLL_INTERVAL_MS);
  }
  return null;
}

// 접수된 작업이 끝날 때까지 기다렸다가 결과를 보여 준다 (파일 검사 · 카메라 촬영 검사 공용). 결과가 나오면 true
async function showJobResult(jobId, msg) {
  const job = await pollJob(jobId, msg);
  if (!job) {
    setMsg(msg, `처리 지연, 나중에 검사 이력에서 확인 (작업 ${String(jobId).slice(0, 8)})`);
  } else if (job.status === "FAILED") {
    setMsg(msg, `작업 실패: ${job.error_message || "AI 추론 오류"}`);
  } else if (job.event_id) {
    const ev = await apiFetch(`/api/v1/events/${encodeURIComponent(job.event_id)}/`);
    renderEventDetail(ev);
    setResultMsg(msg, ev);
    return true;
  }
  return false;
}

/* 카메라 촬영: 요청(C-01) 뒤 카메라 PC 가 사진을 올려 작업 번호가 생길 때까지 상태(C-02)를 조회한다.
 * 시간 초과는 서버가 TIMEOUT 으로 알려 준다. */
const CAPTURE_POLL_INTERVAL_MS = 500;

async function captureAndGetJobId(dev) {
  let capture = await apiFetch("/api/v1/captures/", {
    method: "POST",
    body: JSON.stringify({ device_id: dev.device_id }),
  });
  while (capture.status === "WAITING" || capture.status === "SHOOTING") {
    await sleep(CAPTURE_POLL_INTERVAL_MS);
    capture = await apiFetch(`/api/v1/captures/${capture.capture_id}/`);
  }
  if (!capture.job_id) throw new Error(`촬영 실패: ${capture.error_message || capture.status}`);
  return capture.job_id;
}

async function inspectWithCamera(dev, msg) {
  const finished = await showJobResult(await captureAndGetJobId(dev), msg);
  await reloadRecent();
  return finished;
}

/* 최근 검사는 고른 라인(장치)의 것만 보여 준다. 여러 라인을 맡아도 다른 라인의 판정이 이 라인의 결과로 보이지 않는다.
 * 받는 동안 라인을 바꿨으면 늦게 온 앞 라인의 목록은 버린다(null). */
async function fetchRecent() {
  const device = selectedDevice()?.device_id;
  if (!device) return [];
  const res = await apiFetch(`/api/v1/events/?device=${encodeURIComponent(device)}`);
  return selectedDevice()?.device_id === device ? res.results || [] : null;
}

async function reloadRecent() {
  const items = await fetchRecent();
  if (items) renderRecent(items);
}

// 고른 라인의 결과로 화면을 바꾼다. 검사하려고 고른 사진을 보는 중이면 그 사진은 그대로 둔다
async function showSelectedLine() {
  updateDeviceStatusBar();
  if (!previewing) renderEventDetail(null);
  renderRecent([], "불러오는 중...");   // 받는 동안 앞 라인의 결과가 남아 있지 않게 먼저 비운다
  const items = await fetchRecent();
  if (!items) return;
  renderRecent(items);
  if (items.length && !currentEvent && !previewing) renderEventDetail(items[0]);
}

/* 최근 검사 목록 자동 갱신: 다른 PC 에서 한 검사도 새로고침 없이 보이게 한다.
 * 가장 최근 검사를 보고 있었으면 새 결과로 넘어가고, 지난 검사나 고른 사진을 보는 중이면 목록만 바꾼다. */
const RECENT_POLL_INTERVAL_MS = 5000;
let busy = false;   // 이 화면에서 검사하는 동안에는 검사 쪽이 화면을 바꾼다

// 검사하는 동안에는 라인을 바꿀 수 없게 한다 (끝난 뒤 결과가 다른 라인 화면에 나오지 않게)
function setBusy(on) {
  busy = on;
  document.getElementById("device-select").disabled = on || Boolean(autoRun);
}

async function refreshRecent() {
  if (busy || autoRun || document.hidden) return;
  const before = newestEventId;
  try {
    const items = await fetchRecent();
    if (!items || !items.length || busy || autoRun || newestEventId !== before || items[0].event_id === before) return;
    // 기록이 없던 라인에 첫 검사가 들어오면 비어 있던 결과 칸에 바로 보여 준다
    const watching = before ? currentEvent?.event_id === before : !currentEvent && !previewing;
    renderRecent(items);
    if (watching) renderEventDetail(items[0]);
  } catch (_) {
    // 잠깐 끊긴 것이면 다음 조회에서 이어진다
  }
}

// 고른 라인과 촬영 간격은 이 브라우저에 남겨 다음에 다시 고르지 않게 한다
const SAVED_CHOICES = { "device-select": "inspection_device", "auto-interval": "inspection_interval" };

function restoreChoice(id) {
  const sel = document.getElementById(id);
  const saved = localStorage.getItem(SAVED_CHOICES[id]);
  if ([...sel.options].some((opt) => opt.value === saved)) sel.value = saved;
}

/* 자동 검사: 멈출 때까지 정한 간격으로 카메라 촬영 검사를 되풀이한다.
 * 앞 검사가 끝나야 다음 사진을 찍는다. 검사가 간격보다 길면 끝나는 대로 찍는다.
 * 촬영이나 검사에 실패하면 계속 실패하지 않게 멈추고 이유를 남긴다. */
let autoRun = null;   // 자동 검사 중이면 { stopping, counts }

function autoSummary(counts) {
  const total = counts.OK + counts.NG + counts.UNKNOWN;
  return `${total}건 완료 · 정상 ${counts.OK} · 불량 ${counts.NG} · 판정보류 ${counts.UNKNOWN}`;
}

function updateAutoStatus(next = "") {
  document.getElementById("auto-status").hidden = !autoRun;
  if (!autoRun) return;
  document.getElementById("auto-counts").textContent = autoSummary(autoRun.counts);
  document.getElementById("auto-next").textContent = autoRun.stopping ? "이번 검사까지 하고 멈춤" : next;
}

function updateAutoButton() {
  const btn = document.getElementById("auto-run-btn");
  btn.textContent = !autoRun ? "자동 검사 시작" : autoRun.stopping ? "멈추는 중..." : "자동 검사 중지";
  btn.disabled = Boolean(autoRun && autoRun.stopping);
  btn.classList.toggle("stop", Boolean(autoRun));
  ["device-select", "auto-interval", "camera-run-btn", "inspection-file"].forEach((id) => {
    document.getElementById(id).disabled = Boolean(autoRun);
  });
  updateRunButton();
}

function stopAutoRun() {
  if (!autoRun) return;
  autoRun.stopping = true;
  updateAutoButton();
  updateAutoStatus();
}

async function startAutoRun(dev, msg) {
  const intervalMs = Number(document.getElementById("auto-interval").value) * 1000;
  const counts = { OK: 0, NG: 0, UNKNOWN: 0 };
  let problem = "";
  autoRun = { stopping: false, counts };
  updateAutoButton();
  renderEventDetail(null);
  try {
    while (!autoRun.stopping) {
      const started = Date.now();
      setMsg(msg, "카메라 촬영 중...", "info");
      updateAutoStatus("촬영 · 검사 중");
      if (!(await inspectWithCamera(dev, msg))) {
        problem = msg.textContent;
        break;
      }
      counts[currentEvent.effective_decision || currentEvent.decision] += 1;
      updateAutoStatus();
      while (!autoRun.stopping && Date.now() - started < intervalMs) {
        updateAutoStatus(`${Math.ceil((intervalMs - (Date.now() - started)) / 1000)}초 뒤 촬영`);
        await sleep(200);
      }
    }
  } catch (err) {
    problem = err.message;
  }
  autoRun = null;
  updateAutoButton();
  updateAutoStatus();
  if (problem) {
    renderEventDetail(null);   // 실패했을 때 앞 사진의 결과가 남아 있지 않게 비운다
    setMsg(msg, `자동 검사 멈춤: ${problem} (${autoSummary(counts)})`);
  } else {
    setMsg(msg, `자동 검사 중지: ${autoSummary(counts)}`, true);
  }
}

function updateDeviceStatusBar() {
  const bar = document.getElementById("line-status-bar");
  const dev = selectedDevice();
  const active = Boolean(dev && dev.is_active);
  const running = active && dev.is_running;
  bar.classList.toggle("running", Boolean(running));
  bar.classList.toggle("disabled", Boolean(dev) && !active);
  if (!dev) bar.textContent = "담당 라인 없음";
  else if (!active) bar.textContent = "사용 중지된 라인";
  else bar.textContent = running ? "라인 작동 중" : "라인 멈춤";
  document.getElementById("recent-line").textContent = dev ? dev.device_id : "";
  // 지금 할 수 있는 버튼만 누를 수 있게 한다
  document.getElementById("line-start-btn").disabled = !active || running;
  document.getElementById("line-stop-btn").disabled = !running;
}

// 사진을 골라야 단건 검사를 누를 수 있다. 고른 뒤에는 그 버튼이 다음에 누를 버튼이 된다
function updateRunButton() {
  const picked = filePicked();
  const run = document.getElementById("run-once-btn");
  run.disabled = !picked || Boolean(autoRun);
  run.title = picked ? "" : "검사할 사진 먼저 선택";
  run.classList.toggle("primary", picked);
  document.getElementById("camera-run-btn").classList.toggle("primary", !picked);
}

async function loadInitial() {
  const msg = document.getElementById("inspection-message");
  try {
    devices = await apiFetch("/api/v1/lines/");
    const sel = document.getElementById("device-select");
    sel.textContent = "";
    devices.forEach((d) => {
      const opt = document.createElement("option");
      opt.value = String(d.id);
      opt.textContent = `${d.device_id} (${d.line_name})`;
      sel.appendChild(opt);
    });
    restoreChoice("device-select");
    await showSelectedLine();
  } catch (err) {
    setMsg(msg, err.message);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const msg = document.getElementById("inspection-message");
  const sel = document.getElementById("device-select");
  const autoBtn = document.getElementById("auto-run-btn");
  photoView = createPhotoView(document.getElementById("inspection-canvas"), document.getElementById("photo-note"));
  sel.addEventListener("change", () => {
    setMsg(msg, "");   // 앞 라인의 검사 안내가 새 라인의 안내로 보이지 않게 지운다
    showSelectedLine().catch((err) => setMsg(msg, err.message));
  });
  restoreChoice("auto-interval");
  Object.entries(SAVED_CHOICES).forEach(([id, key]) =>
    document.getElementById(id).addEventListener("change", (e) => localStorage.setItem(key, e.currentTarget.value)));

  // 사진을 검사 사진 칸에 끌어다 놓으면 파일 선택과 똑같이 처리한다
  const photoBox = document.getElementById("photo-box");
  const fileField = document.getElementById("inspection-file");
  const canDrop = (e) => !busy && !fileField.disabled && e.dataTransfer.types.includes("Files");
  photoBox.addEventListener("dragover", (e) => {
    e.preventDefault();   // 막지 않으면 브라우저가 화면을 떠나 사진을 연다
    photoBox.classList.toggle("drop", canDrop(e));
  });
  photoBox.addEventListener("dragleave", () => photoBox.classList.remove("drop"));
  photoBox.addEventListener("drop", (e) => {
    e.preventDefault();
    photoBox.classList.remove("drop");
    if (!canDrop(e) || !e.dataTransfer.files.length) return;
    fileField.files = e.dataTransfer.files;
    fileField.dispatchEvent(new Event("change"));
  });

  setupZoom(photoBox, document.getElementById("photo-zoom-btn"));   // 자동 검사 중에도 새 결과가 큰 사진으로 이어진다

  // 휴대폰: 판정이 첫 화면에 보이게 자주 쓰지 않는 버튼은 접어 둔다 (넓은 화면에서는 항상 보인다)
  const moreBtn = document.getElementById("more-tools-btn");
  const closedText = moreBtn.textContent;
  moreBtn.addEventListener("click", () => {
    const open = document.getElementById("inspection-tools").classList.toggle("open");
    moreBtn.setAttribute("aria-expanded", String(open));
    moreBtn.textContent = open ? "접기" : closedText;
  });

  // 자동 검사는 이 화면이 돌린다. 실수로 닫거나 다른 메뉴로 넘어가 멈추지 않게 한 번 묻는다
  window.addEventListener("beforeunload", (e) => { if (autoRun) e.preventDefault(); });

  document.getElementById("inspection-file").addEventListener("change", (e) => {
    const file = e.currentTarget.files[0];
    updateRunButton();
    if (!file) return;
    setMsg(msg, "");
    previewSelectedFile(file);
  });

  document.getElementById("line-start-btn").addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    if (!sel.value) return;
    btn.disabled = true;
    setMsg(msg, "");
    try {
      const updated = await apiFetch(`/api/v1/lines/${sel.value}/start/`, { method: "POST" });
      devices = devices.map((d) => (d.id === updated.id ? updated : d));
      setMsg(msg, "라인 검사 시작", true);
    } catch (err) {
      setMsg(msg, err.message);
    } finally {
      updateDeviceStatusBar();
    }
  });

  document.getElementById("line-stop-btn").addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    if (!sel.value) return;
    stopAutoRun();
    btn.disabled = true;
    setMsg(msg, "");
    try {
      const updated = await apiFetch(`/api/v1/lines/${sel.value}/stop/`, { method: "POST" });
      devices = devices.map((d) => (d.id === updated.id ? updated : d));
      setMsg(msg, "라인 검사 정지", true);
    } catch (err) {
      setMsg(msg, err.message);
    } finally {
      updateDeviceStatusBar();
    }
  });

  document.getElementById("run-once-btn").addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    const dev = selectedDevice();
    if (!dev) {
      setMsg(msg, "검사할 라인 선택 필요");
      return;
    }
    // 실제 사진이 있어야 검사한다 (이미지 없이 OK 로 저장하는 Mock 경로 제거)
    const fileInput = document.getElementById("inspection-file");
    const file = fileInput && fileInput.files && fileInput.files[0] ? fileInput.files[0] : null;
    if (!file) {
      setMsg(msg, "검사할 배추 이미지 먼저 선택");
      return;
    }
    btn.disabled = true;   // 결과가 나올 때까지 같은 요청을 다시 보내지 않게 한다
    setBusy(true);
    setMsg(msg, "검사 요청 접수 중...", "info");
    try {
      const fd = new FormData();
      fd.append("device_id", dev.device_id);
      fd.append("input_ref", file.name); // 서버가 media/inspect/ 저장 경로로 바꿔 기록
      fd.append("file", file);
      const res = await apiFetch("/api/v1/inspections/", { method: "POST", body: fd });
      if (res.event) {
        // 동기 모드(INSPECTION_ASYNC=0) 응답: 결과가 바로 들어 있다
        renderEventDetail(res.event);
        setResultMsg(msg, res.event);
      } else if (res.status === "FAILED") {
        setMsg(msg, `작업 실패: ${res.error_message || "AI 추론 오류"}`);
      } else if (res.job_id) {
        // 비동기: 202 접수 → 작업 상태 반복 조회 → 완료되면 결과 조회
        await showJobResult(res.job_id, msg);
      }
      await reloadRecent();
    } catch (err) {
      setMsg(msg, err.message);
    } finally {
      setBusy(false);
      updateRunButton();
    }
  });

  document.getElementById("camera-run-btn").addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    const dev = selectedDevice();
    if (!dev) {
      setMsg(msg, "검사할 라인 선택 필요");
      return;
    }
    btn.disabled = true;
    autoBtn.disabled = true;
    setBusy(true);
    renderEventDetail(null);   // 이전 검사 결과가 새로 찍은 사진의 결과로 보이지 않게 비운다
    setMsg(msg, "카메라 촬영 중...", "info");
    try {
      await inspectWithCamera(dev, msg);
    } catch (err) {
      setMsg(msg, err.message);
    } finally {
      setBusy(false);
      btn.disabled = false;
      autoBtn.disabled = false;
    }
  });

  autoBtn.addEventListener("click", () => {
    if (autoRun) {
      stopAutoRun();
      return;
    }
    const dev = selectedDevice();
    if (dev) startAutoRun(dev, msg);
    else setMsg(msg, "검사할 라인 선택 필요");
  });

  async function submitNgAction(actionType, btn) {
    if (!currentEvent) return;
    btn.disabled = true;
    setMsg(msg, "");
    try {
      const updated = await apiFetch(`/api/v1/events/${currentEvent.id}/action/`, {
        method: "POST",
        body: JSON.stringify({ action_type: actionType }),
      });
      // 그사이 다음 검사 결과로 넘어갔으면 되돌리지 않는다
      if (currentEvent && currentEvent.id === updated.id) renderEventDetail(updated);
      const actionLabel = actionType === "REMOVED" ? "제거" : "재투입";
      setMsg(msg, `NG 조치(${actionLabel}) 기록 완료`, true);
      await reloadRecent();
    } catch (err) {
      setMsg(msg, err.message);
    } finally {
      btn.disabled = false;
    }
  }

  document.getElementById("action-remove-btn").addEventListener("click", (e) => submitNgAction("REMOVED", e.currentTarget));
  document.getElementById("action-reinput-btn").addEventListener("click", (e) => submitNgAction("REINSERTED", e.currentTarget));

  updateRunButton();   // 뒤로 가기로 돌아오면 브라우저가 고른 사진을 남겨 두기도 한다
  loadInitial();
  setInterval(refreshRecent, RECENT_POLL_INTERVAL_MS);
});
