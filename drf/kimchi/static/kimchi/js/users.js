/* SCR-07 사용자 관리 (U-01 ~ U-04 — 관리자 전용) */
let lines = [];
const drafts = new Map();   // 승인 전에 고른 라인 {사용자 id: [라인 id]} — 다른 사람을 처리해도 고른 것이 풀리지 않게

function userState(user) {
  if (user.is_staff) return "관리자";
  if (user.approval_status === "PENDING") return "승인 대기";
  if (user.approval_status === "REJECTED") return "반려";
  return user.is_active ? "승인" : "사용 중지";
}

function actionButton(text, username, onClick, primary = false) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = primary ? "small primary" : "small";
  btn.textContent = text;
  btn.setAttribute("aria-label", `${username} ${text}`);
  btn.addEventListener("click", onClick);
  return btn;
}

function userRow(user) {
  const state = userState(user);
  const canLogin = state === "승인";
  const li = document.createElement("li");

  const who = document.createElement("div");
  const name = document.createElement("strong");
  const info = document.createElement("span");
  who.className = "who";
  name.textContent = user.username;
  info.className = "muted";
  info.textContent = state === "승인 대기"
    ? `신청 ${formatKst(user.date_joined)}`
    : `${state} · 마지막 로그인 ${user.last_login ? formatKst(user.last_login) : "없음"}`;
  who.append(name, info);
  li.appendChild(who);

  if (user.is_staff) {   // 관리자는 모든 라인을 쓰고, 이 화면에서 바꾸지 않는다
    const all = document.createElement("span");
    all.className = "muted";
    all.textContent = "모든 라인";
    li.appendChild(all);
    return li;
  }

  // 요청하는 동안 이 줄을 잠가 두 번 눌리지 않게 한다
  async function send(method, body, done) {
    const msg = document.getElementById("users-message");
    li.querySelectorAll("button, input").forEach((el) => { el.disabled = true; });
    drafts.delete(user.id);
    try {
      await apiFetch(`/api/v1/users/${user.id}/`, { method, body: body && JSON.stringify(body) });
      setMsg(msg, `${user.username} ${done}`, true);
    } catch (err) {
      setMsg(msg, `${user.username}: ${err.message}`);
    }
    await loadUsers();   // 실패해도 다시 읽어 서버와 같은 상태를 보여 준다
  }

  // 아직 라인이 없는 신청은 모두 골라 둔 채로 보여 준다. 승인을 눌러야 저장된다
  const saved = canLogin || user.line_ids.length ? user.line_ids : lines.map((line) => line.id);
  const preset = drafts.get(user.id) || saved;
  const picker = document.createElement("div");
  picker.className = "line-picks";
  picker.setAttribute("role", "group");
  picker.setAttribute("aria-label", `${user.username} 담당 라인`);
  const chosen = () => [...picker.querySelectorAll("input:checked")].map((el) => Number(el.value));
  lines.forEach((line) => {
    const label = document.createElement("label");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.value = line.id;
    box.checked = preset.includes(line.id);
    box.addEventListener("change", () => {
      if (canLogin) send("PATCH", { line_ids: chosen() }, "담당 라인 저장 완료");
      else drafts.set(user.id, chosen());
    });
    label.append(box, line.line_name);
    label.title = `${line.device_id} · ${line.name}`;
    picker.appendChild(label);
  });

  const buttons = document.createElement("div");
  buttons.className = "row";
  if (!canLogin) {
    buttons.appendChild(actionButton("승인", user.username, () =>
      send("PATCH", { approval_status: "APPROVED", line_ids: chosen() }, "승인 완료"), true));
  }
  if (canLogin) {
    // 비밀번호도 코드도 잊은 사람에게 전해 준다. 새 비밀번호는 본인이 비밀번호 찾기에서 정한다
    buttons.appendChild(actionButton("복구 코드", user.username, async () => {
      const msg = document.getElementById("users-message");
      if (!window.confirm(`${user.username} 의 복구 코드를 새로 만들까요?\n\n본인이 적어 둔 예전 코드는 쓸 수 없게 됩니다.`)) return;
      try {
        const data = await apiFetch(`/api/v1/users/${user.id}/recovery-code/`, { method: "POST" });
        setMsg(msg, `${user.username} 복구 코드 ${data.recovery_code} (지금만 표시, 로그인 화면의 비밀번호 찾기에서 사용)`, true);
        msg.scrollIntoView({ block: "center" });
      } catch (err) {
        setMsg(msg, `${user.username}: ${err.message}`);
      }
    }));
  }
  if (state !== "반려") {
    const text = state === "승인 대기" ? "반려" : "승인 취소";
    buttons.appendChild(actionButton(text, user.username, () =>
      send("PATCH", { approval_status: "REJECTED" }, `${text} 완료`)));
  }
  buttons.appendChild(actionButton("삭제", user.username, () => {
    const question = `${user.username} 계정을 삭제할까요?\n\n되돌릴 수 없습니다. 검사 기록은 남고, 검사한 사람 표시만 지워집니다.`;
    if (window.confirm(question)) send("DELETE", null, "삭제 완료");
  }));

  li.append(picker, buttons);
  return li;
}

function fillList(name, users, emptyText) {
  const list = document.getElementById(`${name}-list`);
  document.getElementById(`${name}-count`).textContent = `${users.length}명`;
  list.replaceChildren(...users.map(userRow));
  if (!users.length) {
    const li = document.createElement("li");
    li.className = "muted";
    li.textContent = emptyText;
    list.appendChild(li);
  }
}

async function loadUsers() {
  try {
    const data = await apiFetch("/api/v1/users/");
    lines = data.lines;
    fillList("pending", data.users.filter((u) => u.approval_status === "PENDING"), "기다리는 가입 신청 없음");
    fillList("member", data.users.filter((u) => u.approval_status !== "PENDING"), "사용자 없음");
  } catch (err) {
    setMsg(document.getElementById("users-message"), err.message);
  }
}

document.addEventListener("DOMContentLoaded", loadUsers);
