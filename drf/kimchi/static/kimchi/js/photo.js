/* 검사 사진 표시 — 검사(SCR-03) · 검사 이력(SCR-04) · 판정 검토(SCR-08) 화면이 함께 쓴다.
 * 사진은 I-07 로 받아 그린다 (JWT 헤더가 필요해 <img src> 로는 못 부른다). bbox 는 0~1 비율이라
 * 캔버스를 사진 비율로 맞추면 그대로 곱해 쓸 수 있다. */
const CANVAS_WIDTH = 2080;            // 크게 보기에서도 작은 이물이 흐리지 않게 화면 표시 폭보다 크게 그린다
const CANVAS_EMPTY_HEIGHT = 1040;
const CANVAS_FONT = `600 52px ${getComputedStyle(document.body).fontFamily}`;

// 서버가 보관 중인 사진이 있는 검사인지. 시연 데이터(demo/)와 보관 기간이 지난 사진(archived/)은 파일이 없다
function hasPhoto(ev) {
  return /^(media\/)?inspect\//.test(ev.input_ref || "");
}

function imageUrl(ev) {
  return `/api/v1/events/${encodeURIComponent(ev.event_id)}/image/`;
}

function loadImage(blob) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("사진을 표시할 수 없는 형식")); };
    img.src = url;
  });
}

// 사진(없으면 어두운 배경)을 깔고 캔버스 크기를 사진 비율에 맞춘다
function drawBackground(canvas, img) {
  canvas.width = CANVAS_WIDTH;
  canvas.height = img ? Math.round((CANVAS_WIDTH * img.naturalHeight) / img.naturalWidth) : CANVAS_EMPTY_HEIGHT;
  const ctx = canvas.getContext("2d");
  ctx.font = CANVAS_FONT;
  if (img) {
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  } else {
    ctx.fillStyle = "#1b2a26";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
  return ctx;
}

// 글자표 크기와 위치. 캔버스 밖으로 나가지 않게 안쪽으로 맞춘다
const LABEL_HEIGHT = 72;
function labelRect(ctx, text, x, y) {
  const w = ctx.measureText(text).width + 32;
  return {
    x: Math.max(0, Math.min(x, ctx.canvas.width - w)),
    y: Math.max(0, Math.min(y, ctx.canvas.height - LABEL_HEIGHT)),
    w,
    h: LABEL_HEIGHT,
  };
}

// 사진 위에서도 읽히게 글자 뒤에 바탕을 깐다
function drawLabel(ctx, text, x, y, background) {
  const r = labelRect(ctx, text, x, y);
  ctx.fillStyle = background;
  ctx.fillRect(r.x, r.y, r.w, r.h);
  ctx.fillStyle = "#ffffff";
  ctx.fillText(text, r.x + 16, r.y + 54);
}

function overlaps(a, b) {
  return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
}

function drawDetections(ctx, detections) {
  const { width, height } = ctx.canvas;
  const items = detections.filter((d) => d.bbox).map((d) => {
    const [x1, y1, x2, y2] = d.bbox;
    return {
      isNg: d.display_status === "NG",
      text: `${d.class_label_ko} ${(d.confidence * 100).toFixed(0)}%`,
      box: { x: x1 * width, y: y1 * height, w: Math.max((x2 - x1) * width, 20), h: Math.max((y2 - y1) * height, 20) },
    };
  });

  // 글자표가 다른 이물 상자나 앞서 놓은 글자표를 가리지 않게 위 → 아래 → 오른쪽 → 왼쪽 순서로 빈자리를 찾는다
  const taken = items.map((it) => it.box);
  items.forEach(({ text, box, isNg }) => {
    const w = ctx.measureText(text).width + 32;
    const spots = [
      [box.x, box.y - LABEL_HEIGHT - 8],
      [box.x, box.y + box.h + 8],
      [box.x + box.w + 8, box.y],
      [box.x - w - 8, box.y],
    ].map(([x, y]) => labelRect(ctx, text, x, y));
    const spot = spots.find((r) => !taken.some((t) => overlaps(r, t))) || spots[0];
    taken.push(spot);
    drawLabel(ctx, text, spot.x, spot.y, isNg ? "#bf281d" : "#714600");
  });

  // 상자는 마지막에 그려서 빈자리가 없을 때도 글자표에 가려지지 않게 한다
  items.forEach(({ box, isNg }) => {
    ctx.save();
    ctx.strokeStyle = isNg ? "#e23a2c" : "#f0b400";
    ctx.lineWidth = 8;
    if (!isNg) ctx.setLineDash([24, 16]);
    ctx.strokeRect(box.x, box.y, box.w, box.h);
    ctx.restore();
  });
}

/* 사진 한 칸(캔버스 + 안내 글)을 맡는다. 사진을 받는 동안 다른 검사를 누르면 늦게 온 사진은 버린다.
 * 안내는 캔버스에 그리지 않는다. 좁은 화면에서 글자가 함께 줄어들어 읽을 수 없다. */
function createPhotoView(canvas, note) {
  let seq = 0;
  let last = { eventId: null, img: null };   // 같은 검사를 다시 그릴 때(NG 조치 등) 사진을 또 받지 않는다

  function clear(text) {
    seq += 1;
    drawBackground(canvas, null);
    note.textContent = text;
  }

  async function showFile(file) {
    const mine = ++seq;
    let img = null;
    let text = "검사 전 미리보기";
    try {
      img = await loadImage(file);
    } catch (err) {
      text = err.message;
    }
    if (mine !== seq) return;
    drawBackground(canvas, img);
    note.textContent = text;
  }

  // 사진이 없어도(시연 데이터 등) 검출 위치는 보여 준다
  async function showEvent(ev) {
    const mine = ++seq;
    let img = last.eventId === ev.event_id ? last.img : null;
    let text = "";
    if (!img && !hasPhoto(ev)) {
      text = "저장된 검사 사진 없음";
    } else if (!img) {
      drawBackground(canvas, null);
      note.textContent = "검사 사진 불러오는 중...";
      try {
        img = await loadImage(await apiFetch(imageUrl(ev), { asBlob: true }));
      } catch (err) {
        text = err.message;
      }
      if (mine !== seq) return;              // 그사이 다른 검사 · 사진을 골랐다
      if (img) last = { eventId: ev.event_id, img };
    }
    drawDetections(drawBackground(canvas, img), ev.detections || []);
    note.textContent = text;
  }

  return { clear, showFile, showEvent };
}

// 크게 보기: 버튼으로 열고, 사진을 누르거나 Esc 로 닫는다
function setupZoom(box, button) {
  button.addEventListener("click", () => box.classList.add("zoom"));
  box.addEventListener("click", () => box.classList.remove("zoom"));
}
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") document.querySelectorAll(".photo-box.zoom").forEach((box) => box.classList.remove("zoom"));
});

// 상세 칸에 넣는 사진: 제목 줄(크게 보기 버튼) + 이물 위치를 그린 사진
function eventPhoto(ev) {
  const head = document.createElement("div");
  const title = document.createElement("h2");
  const button = document.createElement("button");
  const box = document.createElement("div");
  const canvas = document.createElement("canvas");
  const note = document.createElement("p");
  head.className = "panel-head section";
  title.textContent = "검사 사진";
  button.type = "button";
  button.className = "small";
  button.textContent = "크게 보기";
  button.title = "사진을 누르거나 Esc 로 닫기";
  box.className = "photo-box";
  canvas.className = "photo";
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", "검사 사진과 찾은 이물 위치");
  note.className = "photo-note";
  head.append(title, button);
  box.append(canvas, note);
  setupZoom(box, button);
  createPhotoView(canvas, note).showEvent(ev);
  const wrap = document.createElement("div");
  wrap.append(head, box);
  return wrap;
}

/* 목록의 작은 사진 (I-07 ?size=small). 한 번 받은 사진은 화면을 떠날 때까지 다시 받지 않는다 */
const smallPhotos = new Map();   // event_id → 사진 주소(Promise)

function smallPhoto(ev) {
  const box = document.createElement("span");
  box.className = "thumb";
  const showNone = () => { box.textContent = "사진 없음"; };
  if (!hasPhoto(ev)) {
    showNone();
    return box;
  }
  if (!smallPhotos.has(ev.event_id)) {
    smallPhotos.set(ev.event_id, apiFetch(`${imageUrl(ev)}?size=small`, { asBlob: true }).then((blob) => URL.createObjectURL(blob)));
  }
  smallPhotos.get(ev.event_id).then((url) => {
    const img = document.createElement("img");
    img.src = url;
    img.alt = "";   // 같은 줄의 판정 · 시각이 설명한다
    box.replaceChildren(img);
  }).catch(() => {
    smallPhotos.delete(ev.event_id);
    showNone();
  });
  return box;
}
