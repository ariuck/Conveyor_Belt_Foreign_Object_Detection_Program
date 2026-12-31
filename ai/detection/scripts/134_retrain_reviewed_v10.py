"""사람이 확인한 이물 라벨로 이물 모델을 다시 학습하고, Val 로 지금 모델과 비교한다. GPU 필요. Test 는 고른 뒤 test 단계에서 한 번만 본다.

    .venv/bin/python scripts/134_retrain_reviewed_v10.py build | train | average | val | effect | test
이유: 이물 라벨 114곳을 확인해 Train 에서 고칠 곳이 나왔다 (scripts/133). 라벨만 바꾸고 나머지 조건은 앞 실험과 똑같이 두어 라벨의 효과만 본다.
학습 (10 epoch · lr0 0.0002 · 사진 709장, 12개):
  exp381 ~ 383  soup3_v6_cp3 에서 시작, 확실한 답만 반영          대조군 exp296 ~ 298
  exp384 ~ 386  위와 같고 보류한 답까지 모두 반영                  대조군 exp296 ~ 298
  exp387 ~ 389  확실한 답 + 작은 조각 합성                        대조군 exp312 ~ 314
  exp390 ~ 392  잎/종이 도우미 exp266 ~ 268 에서 시작, 확실한 답
effect: 라벨만 다른 대조군과 새 모델을 Val 로 비교한다.
average: 시작 모델과 새 모델의 가중치를 반씩 평균한다. 학습 없이 만들 수 있다.
고르는 규칙 (결과를 보기 전에 정함, 2026-12-30). 확인한 라벨의 Val 이물 mAP50-95 가 가장 높은 후보 하나를 고르고, 지금 모델과 비교해 모두 만족할 때만 바꾼다:
  ① 확인한 라벨과 원래 라벨 둘 다에서 점수가 높다
  ② Val 사진을 1,000번 다시 뽑았을 때 90% 이상에서 점수가 높다 (우연히 높은 것을 거르기 위해)
  ③ 확신도 0.25 에서 찾은 이물이 줄지 않고, 틀린 표시가 5곳 넘게 늘지 않는다
최종 모델(이물 부분 6개)과 PC 서비스 모델(3개)을 따로 고른다.
"""
import csv
import importlib.util
import os
import pickle
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ["KIMCHI_DATA"] = "v10"
argv, sys.argv = sys.argv, sys.argv[:1]
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src import registry  # noqa: E402


def load(n, f):
    s = importlib.util.spec_from_file_location(n, ROOT / "scripts" / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m71, m133 = load("m71", "71_small_fragments_v10.py"), load("m133", "133_review_foreign_labels.py")
OUT, W, H = ROOT / "data/yolo_v10_aug/foreign_fix", 4848, 2704
SEEDS, OLD, HELPER = m71.SEEDS, m71.OLD, [m71.HELPER[i] for i in (1, 2, 0)]        # seed 123 · 7 · 42 순서
GROUPS = {  # 이름: (첫 번호, 시작 모델, 라벨, 대조군)
    "fix": (381, OLD, "apply", m71.CONTROL), "fixall": (384, OLD, "all", m71.CONTROL),
    "fixfrag": (387, OLD, "apply", m71.NEW), "fixhelper": (390, HELPER, "apply", m71.CONTROL)}
NEW = {g: [f"exp{a + i}_v10_{g}_seed{s}" for i, s in enumerate(SEEDS)] for g, (a, *_) in GROUPS.items()}
AVG = {g: [f"avg_v10_{g}_seed{s}" for s in SEEDS] for g in GROUPS}
USES = {"apply": ("반영",), "all": ("반영", "보류")}
IDS = dict(zip(m133.KINDS, (0, 1, 2, 3, 6)))


def list_of(control):
    d = ROOT / "data/yolo_v10_aug" / ("fragments" if "fragments" in control else "")
    return d / f"train_{control}.txt", d / f"{control}.yaml"


def fixes(uses):
    a = {r["id"]: r["answer"] for r in m133.read(m133.ITEMS.with_name("foreign_answers.csv")) if r["use"] in uses and r["answer"] in m133.KINDS[:6]}
    out = {}
    for r in m133.read(m133.ITEMS):
        if r["split"] == "train" and a.get(r["id"], r["label"]) != r["label"]:
            out.setdefault(r["stem"], []).append((np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")]), r["label"], a[r["id"]]))
    return out


def fix_label(lines, todo):
    """YOLO 라벨 줄에 답을 반영한다"""
    lines = [x.split() for x in lines if x.strip()]
    for box, old, new in todo:
        if old == "라벨 없음":
            x1, y1, x2, y2 = box
            lines.append([str(IDS[new]), *(f"{v:.6f}" for v in ((x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H))])
            continue
        v = np.array([[float(z) for z in r[1:5]] for r in lines]) * [W, H, W, H]
        d = np.abs(np.hstack([v[:, :2] - v[:, 2:] / 2, v[:, :2] + v[:, 2:] / 2]) - box).max(1)
        i = int(d.argmin())
        assert d[i] < 1 and int(lines[i][0]) == IDS[old], (box, old, d[i])
        if new == "라벨 없음":
            lines.pop(i)
        else:
            lines[i][0] = str(IDS[new])
    return "\n".join(" ".join(r) for r in lines) + "\n"


def build():
    if (OUT / "done.txt").is_file():
        return
    shutil.rmtree(OUT, ignore_errors=True)
    msg = []
    for kind, uses in USES.items():
        todo, hit = fixes(uses), {}
        for d in ("images/train", "labels/train"):
            (OUT / kind / d).mkdir(parents=True)
        for g, (_, _, k, control) in GROUPS.items():
            if k != kind:
                continue
            for c, n in zip(control, NEW[g]):
                txt, cfg = list_of(c)
                new = []
                for f in map(Path, txt.read_text(encoding="utf-8").split()):
                    q = OUT / kind / "images/train" / f.name
                    if not q.exists():
                        q.symlink_to(f.resolve())       # 사진은 그대로, 라벨만 새로 쓴다
                        fix = todo.get("_".join(f.stem.split("_")[:2]), [])
                        src = Path(str(f).replace("/images/", "/labels/")).with_suffix(".txt")
                        (OUT / kind / "labels/train" / f"{f.stem}.txt").write_text(fix_label(src.read_text(encoding="utf-8").splitlines(), fix), encoding="utf-8")
                        hit[f.stem] = len(fix)
                    new.append(str(q))
                (OUT / f"train_{n}.txt").write_text("\n".join(new) + "\n", encoding="utf-8")
                y = yaml.safe_load(cfg.read_text(encoding="utf-8"))
                y["train"] = str(OUT / f"train_{n}.txt")
                (OUT / f"{n}.yaml").write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False), encoding="utf-8")
        base = {k for k in hit if len(k.split("_")) == 2}
        assert set(todo) <= base, "고칠 사진이 학습 목록에 없습니다"
        msg.append(f"{kind}: 고친 곳 {sum(hit[k] for k in base)} (사진 {len(todo)}장) · 합성 사진에 옮긴 곳 {sum(v for k, v in hit.items() if k not in base)}")
    (OUT / "done.txt").write_text("\n".join(msg) + "\n", encoding="utf-8")
    print(*msg, sep="\n", flush=True)


def train():
    build()
    t22 = load("t22", "22_train_v6.py")
    for g, (_, start, _, _) in GROUPS.items():
        for i, n in enumerate(NEW[g]):
            if registry.weight_path(n).exists():
                continue
            ref = t22.RUNS[f"exp{296 + i}"]["change"]
            cond = {**t22.v5.tb.BASELINE, **ref, "model_name": str(registry.find_weight(start[i]))}
            res = t22.train_detector(data_yaml=str(OUT / f"{n}.yaml"), project=str(ROOT / "runs"), name=n, **cond)
            assert all(ok for ok, _ in t22.check_training(res).values()), n
            t22.copy_weight(res["best"], registry.weight_path(n))
            print(f"{n} {res['seconds'] // 60}분", flush=True)


def average():
    import torch
    for g, (_, start, _, _) in GROUPS.items():
        for a, b, n in zip(start, NEW[g], AVG[g]):
            q = registry.weight_path(n)
            if q.exists():
                continue
            A, B = (torch.load(registry.find_weight(x), map_location="cpu", weights_only=False) for x in (a, b))
            sa, sb = ((x.get("ema") or x["model"]).float().state_dict() for x in (A, B))
            assert sa.keys() == sb.keys(), n
            m = (B.get("ema") or B["model"]).float()
            m.load_state_dict({k: (sa[k] + sb[k]) / 2 if sb[k].is_floating_point() else sb[k] for k in sb})
            torch.save({**B, "model": m.half(), "ema": None, "optimizer": None}, q)
            print(q.name, flush=True)


FINAL = {"지금 3개": OLD, "fix": NEW["fix"], "fixall": NEW["fixall"], "지금 + fix": OLD + NEW["fix"], "지금 + fixall": OLD + NEW["fixall"], "지금 + fixfrag": OLD + NEW["fixfrag"],
         "평균 fix": AVG["fix"], "평균 fixall": AVG["fixall"], "평균 fixfrag": AVG["fixfrag"], "평균 fix + 평균 fixfrag": AVG["fix"] + AVG["fixfrag"]}
HELP = {"지금 도우미": HELPER, "fix 도우미": NEW["fixhelper"], "평균 도우미": AVG["fixhelper"], "지금 + fix 도우미": HELPER + NEW["fixhelper"]}
SERVICE = {"지금 3개": OLD, "fix": NEW["fix"], "fixall": NEW["fixall"], "fixfrag": NEW["fixfrag"], "평균 fix": AVG["fix"], "평균 fixall": AVG["fixall"], "평균 fixfrag": AVG["fixfrag"]}


def merge(sp, base, helper=None):
    """configs/best_model_v11_2.yaml 과 같은 순서로 합친다 (갈변 제외). helper 가 없으면 서비스처럼 WBF 만 한다"""
    from src.ensemble import replace_class
    from src.fusion import weighted_box_fusion as wbf
    F = {n: pickle.load(open(m71.CACHE / f"fo_{n}.pkl", "rb"))["pred"] for n in dict.fromkeys(base + (helper or []))}
    shift, out = np.array(yaml.safe_load(open("configs/best_model_v11_2.yaml", encoding="utf-8"))["box_shift"]), {}
    for k in (k for k in F[base[0]] if k[0] == sp):
        b = [F[n][k] for n in base]
        x, s, c = wbf(b, 0.7, 300)
        if helper:
            only = [tuple(np.asarray(v)[np.asarray(p[2]) == 0] for v in p) for p in b + [F[n][k] for n in helper]]
            x, s, c = replace_class((x, s, c), wbf(only, 0.8, 300), 0)
            x = np.clip(np.asarray(x, np.float32).reshape(-1, 4) + shift, 0, [W, H, W, H])
        out[k[1]] = np.asarray(x, np.float32).reshape(-1, 4), np.asarray(s), np.asarray(c).astype(int)
    return out


def truth(sp):
    m = m133.m131()
    return m, {"원래": m.truths()[sp, "원래"], "확인": m133.fixed(m.truths(), ("반영",))[0][sp, "원래"]}


def score_one(job):
    sp, name, base, helper, boot = job
    m, G = truth(sp)
    ap, P, r, S = m.B.load_ap(), merge(sp, base, helper), {"구성": name, "모델 수": len(base) + len(helper or [])}, {}
    ks = list(G["원래"])
    for lab, g in G.items():
        D = {}
        for c in m.B.CLS:
            p = [(P[k][0][P[k][2] == c], P[k][1][P[k][2] == c].astype(np.float32)) for k in ks]
            q = [np.asarray(g[k][0])[g[k][1] == c].astype(np.float32) for k in ks]
            D[c] = ap.hits(p, q), p, q
        one = lambda c, o, D=D: ap.ap(*([x[i] for i in o] for x in D[c]))[0] if sum(len(D[c][2][i]) for i in o) else np.nan  # noqa: E731
        A = {c: float(one(c, range(len(ks)))) for c in m.B.CLS}
        r[f"{lab} 이물 mAP50-95"] = float(np.mean(list(A.values())))
        if lab == "확인":
            r |= {m.B.CLS[c]: v for c, v in A.items()}
            rng = np.random.default_rng(0)
            S = np.array([np.nanmean([one(c, o) for c in m.B.CLS]) for o in (rng.integers(0, len(ks), len(ks)) for _ in range(boot))])
            fo = [np.asarray(g[k][0])[g[k][1] != 5] for k in ks]
            F = [m.B.found(d[0][d[1] >= .25], x) for d, x in zip((m.B.one_name(*P[k]) for k in ks), fo)]
            r["찾음"], r["틀린 표시"], r["이물 수"] = int(sum((f >= 0).sum() for f in F)), int(sum((f < 0).sum() for f in F)), sum(map(len, fo))
    return r, S


def scores(sp, picks=None):
    m71.load("t70", "70_compare_foreign_objects_v10.py").run([*OLD, *HELPER, *sum(NEW.values(), []), *sum(AVG.values(), [])])
    J = {"최종": [(f"{a} · {b}", x, y) for a, x in FINAL.items() for b, y in HELP.items()], "서비스": [(a, x, None) for a, x in SERVICE.items()]}
    rows = []
    with ProcessPoolExecutor(6) as ex:
        for use, js in J.items():
            if picks:       # Test 는 지금 모델과 고른 후보만
                js = [j for j in js if j[0] in (js[0][0], picks[use])]
            R = [r for r, _ in ex.map(score_one, [(sp, *j, 0) for j in js])]
            now, new = R[0], max(R[1:], key=lambda r: r["확인 이물 mAP50-95"])
            by = {j[0]: j for j in js}
            (_, a), (_, b) = ex.map(score_one, [(sp, *by[r["구성"]], 1000) for r in (now, new)])
            d = b - a
            ok = {"①": all(new[f"{k} 이물 mAP50-95"] > now[f"{k} 이물 mAP50-95"] for k in ("확인", "원래")), "②": (d > 0).mean() >= .9,
                  "③": new["찾음"] >= now["찾음"] and new["틀린 표시"] <= now["틀린 표시"] + 5}
            rows += [{"구간": sp, "쓰는 곳": use, "고름": "지금" if r is now else "후보" if r is new else "", **{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}} for r in R]
            print(f"\n[{use} · {sp}] 지금 {now['확인 이물 mAP50-95']:.4f} → {new['구성']} {new['확인 이물 mAP50-95']:.4f} · 원래 라벨 {now['원래 이물 mAP50-95']:.4f} → {new['원래 이물 mAP50-95']:.4f}"
                  f" · 다시 뽑기에서 높은 비율 {(d > 0).mean():.1%} (95% 구간 {np.percentile(d, 2.5):+.4f} ~ {np.percentile(d, 97.5):+.4f}) · 찾음 {now['찾음']} → {new['찾음']} · 틀린 표시 {now['틀린 표시']} → {new['틀린 표시']}")
            if sp == "val":
                print("  기준:", {k: "만족" if v else "불만족" for k, v in ok.items()}, "→", "바꾼다" if all(ok.values()) else "지금 모델 유지")
    with open(ROOT / f"reports/label_review/retrain_{sp}.csv", "w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, rows[0], lineterminator="\n")
        w.writeheader(), w.writerows(rows)
    for r in sorted(rows, key=lambda r: (r["쓰는 곳"], -r["확인 이물 mAP50-95"])):
        print(*list(r.values())[1:], sep=" | ")


def effect():
    """라벨만 다른 모델 3개 묶음끼리 비교한다"""
    m71.load("t70", "70_compare_foreign_objects_v10.py").run(sum([GROUPS[g][3] + NEW[g] for g in ("fix", "fixall", "fixfrag")], []))
    rows = []
    with ProcessPoolExecutor(6) as ex:
        for g in ("fix", "fixall", "fixfrag"):
            (a, x), (b, y) = ex.map(score_one, [("val", n, k, None, 1000) for n, k in (("대조군", GROUPS[g][3]), (g, NEW[g]))])
            d, k = y - x, "확인 이물 mAP50-95"
            rows.append({"라벨": g, "대조군": round(a[k], 4), "새 모델": round(b[k], 4), "다시 뽑기에서 높은 비율": round(float((d > 0).mean()), 3),
                         "차이 하한": round(float(np.percentile(d, 2.5)), 4), "차이 상한": round(float(np.percentile(d, 97.5)), 4)})
            print(*rows[-1].values(), sep=" | ")
    with open(ROOT / "reports/label_review/retrain_effect.csv", "w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, rows[0], lineterminator="\n")
        w.writeheader(), w.writerows(rows)


def test():
    v = m133.read(ROOT / "reports/label_review/retrain_val.csv")
    scores("test", {r["쓰는 곳"]: r["구성"] for r in v if r["고름"] == "후보"})


if __name__ == "__main__":
    {"build": build, "train": train, "average": average, "val": lambda: scores("val"), "effect": effect, "test": test}[argv[1]]()
