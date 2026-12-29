/* SCR-01 회원가입 / SCR-02 로그인 (A-01, A-02) */
document.addEventListener("DOMContentLoaded", () => {
  const loginForm = document.getElementById("login-form");
  const loginMsg = document.getElementById("login-message");
  const forgotBtn = document.getElementById("forgot-password-btn");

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

  if (forgotBtn) {
    forgotBtn.addEventListener("click", () => {
      setMsg(loginMsg, "비밀번호 초기화는 관리자에게 요청", false);
    });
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

  const signupForm = document.getElementById("signup-form");
  const signupMsg = document.getElementById("signup-message");
  if (signupForm) {
    signupForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = document.getElementById("signup-submit-btn");
      const username = document.getElementById("signup-username").value.trim();
      const password = document.getElementById("signup-password").value;
      const password2 = document.getElementById("signup-password2").value;

      if (password !== password2) {
        setMsg(signupMsg, "비밀번호 확인 불일치");
        return;
      }
      btn.disabled = true;
      setMsg(signupMsg, "");
      try {
        await apiFetch("/api/v1/auth/signup/", {
          method: "POST",
          body: JSON.stringify({ username, password, password2 }),
        });
        window.location.href = "/login/?registered=1";
      } catch (err) {
        setMsg(signupMsg, err.message);
      } finally {
        btn.disabled = false;
      }
    });
  }
});
