/* SCR-01 회원가입 / SCR-02 로그인 · 비밀번호 찾기 / 내 복구 코드 (A-01, A-02, A-07, A-08) */

// 서버가 한 번만 주는 복구 코드를 입력 칸 대신 보여 준다. 적기 전에 다른 화면으로 넘어가지 않게 저절로 이동하지 않는다
function showRecoveryCode(form, code) {
  const panel = document.getElementById("recovery-result");
  const note = document.getElementById("recovery-copy-message");
  form.hidden = true;
  form.reset();
  document.getElementById("recovery-code").textContent = code;
  document.getElementById("recovery-copy-btn").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(code);
      note.textContent = "복사 완료";
    } catch (_) {
      note.textContent = "복사 실패, 직접 적어 주세요";
    }
  });
  panel.hidden = false;
  panel.focus();
}

// 입력 → 요청 → 복구 코드 표시. 가입 · 비밀번호 찾기 · 코드 만들기가 같이 쓴다
function setupCodeForm(name, url, readBody) {
  const form = document.getElementById(`${name}-form`);
  if (!form) return;
  const msg = document.getElementById(`${name}-message`);
  const btn = document.getElementById(`${name}-submit-btn`);
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const value = (id) => document.getElementById(`${name}-${id}`).value;
    const body = readBody(value);
    if (body.password2 !== undefined && body.password !== body.password2) {
      setMsg(msg, "비밀번호 확인 불일치");
      return;
    }
    btn.disabled = true;
    setMsg(msg, "");
    try {
      const data = await apiFetch(url, { method: "POST", body: JSON.stringify(body) });
      showRecoveryCode(form, data.recovery_code);
    } catch (err) {
      setMsg(msg, err.message);
    } finally {
      btn.disabled = false;
    }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  const loginForm = document.getElementById("login-form");
  const loginMsg = document.getElementById("login-message");

  if (loginMsg) {
    const params = new URLSearchParams(window.location.search);
    if (params.get("expired") === "1") {
      clearTokens();
      setMsg(loginMsg, "로그인 만료, 다시 로그인 필요");
    } else if (localStorage.getItem(ACCESS_TOKEN_KEY) || localStorage.getItem(REFRESH_TOKEN_KEY)) {
      // 이미 로그인한 상태로 /login/ 에 오면 검사 화면으로 (토큰이 유효한지는 /me 로 확인)
      getCurrentUser().then(() => window.location.replace(safeNextPath(params.get("next")))).catch(() => {});
    }
    if (params.get("registered") === "1") {
      setMsg(loginMsg, "가입 신청 완료, 관리자 승인 후 로그인 가능", true);
    }
  }

  if (loginForm) {
    loginForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = document.getElementById("login-submit-btn");
      const username = document.getElementById("login-username").value.trim();
      const password = document.getElementById("login-password").value;
      if (!username || !password) {
        setMsg(loginMsg, "아이디와 비밀번호 모두 입력");
        return;
      }
      btn.disabled = true;
      setMsg(loginMsg, "");
      try {
        const data = await apiFetch("/api/v1/auth/login/", {
          method: "POST",
          body: JSON.stringify({ username, password }),
        });
        saveTokens(data);   // access_token · refresh_token → localStorage (api.js)
        // ?next= 가 있으면 보던 화면으로 (만료로 튕겨 나온 경우), 없으면 검사 화면
        window.location.href = safeNextPath(new URLSearchParams(window.location.search).get("next"));
      } catch (err) {
        setMsg(loginMsg, err.message);
      } finally {
        btn.disabled = false;
      }
    });
  }

  setupCodeForm("signup", "/api/v1/auth/signup/", (value) => ({
    username: value("username").trim(), password: value("password"), password2: value("password2"),
  }));
  setupCodeForm("reset", "/api/v1/auth/password-reset/", (value) => ({
    username: value("username").trim(), recovery_code: value("code").trim(),
    password: value("password"), password2: value("password2"),
  }));
  setupCodeForm("account", "/api/v1/auth/recovery-code/", (value) => ({ password: value("password") }));
});
