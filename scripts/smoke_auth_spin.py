"""P1/P2/P3/P4 后端冒烟：注册→登录→画像→今天吃什么→审计。

对着真实 uvicorn（http://127.0.0.1:8000）跑，
因为 asyncpg 连接池绑定事件循环，TestClient 每请求一个新 loop 会把它弄坏。
"""
import json
import sys
import uuid

from httpx import Client

client = Client(base_url="http://127.0.0.1:8000", timeout=90.0)
ok = True


def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name + (f"  {extra}" if extra else ""))
    if not cond:
        ok = False


r = client.get("/healthz")
check("healthz", r.status_code == 200)

uname = "t" + uuid.uuid4().hex[:8]
r = client.post("/v1/auth/register", json={"username": uname, "password": "cook12345",
                                           "display_name": "测试员"})
d = r.json()
check("register", d.get("ok") and d["data"]["token"], str(d)[:200])
token = d["data"]["token"]
H = {"Authorization": f"Bearer {token}"}

r = client.post("/v1/auth/login", json={"username": uname, "password": "cook12345"})
check("login", r.json().get("ok"), str(r.json())[:160])

r = client.post("/v1/auth/login", json={"username": uname, "password": "wrongpass"})
check("login wrong pw rejected", not r.json().get("ok"))

r = client.get("/v1/auth/me", headers=H)
check("me", r.json()["data"]["username"] == uname, str(r.json())[:120])

r = client.get("/v1/chat", headers={})
r2 = client.post("/v1/chat", json={"message": "hi", "session_id": "s1", "stream": False})
check("chat without token 401", r2.status_code == 401, str(r2.status_code))

r = client.post("/v1/profile", headers=H, json={"items": [{"kind": "allergy", "value": "花生"}]})
check("manual profile add", r.json().get("ok"), str(r.json())[:160])

r = client.get("/v1/profile", headers=H)
data = r.json()["data"]
check("profile dual zones", data["stats"]["manual"] >= 1, json.dumps(data["stats"], ensure_ascii=False))

r = client.get("/v1/meal-spin/questions", headers=H)
qs = r.json()["data"]["questions"]
check("spin questions", len(qs) == 5, str([q["id"] for q in qs]))

answers = {q["id"]: q["options"][0]["value"] for q in qs}
r = client.post("/v1/meal-spin/spin", headers=H, json={"answers": answers})
d = r.json()
check("spin result", d.get("ok") and len(d["data"]["dishes"]) == 3,
      str(d.get("error"))[:160])
if d.get("ok"):
    for dish in d["data"]["dishes"]:
        print("   -", dish["name"], dish["category"], dish["time_minutes"], "|", dish["line"])
    print("   opening:", d["data"]["opening"])
    print("   pool:", d["data"]["pool_size"], "dice:", d["data"]["dice"])

# 随机性：同样答案连抽 5 次，看名字集合是否变化
seen = set()
for _ in range(5):
    rr = client.post("/v1/meal-spin/spin", headers=H, json={"answers": answers}).json()
    if rr.get("ok"):
        seen.add(tuple(sorted(x["name"] for x in rr["data"]["dishes"])))
check("spin randomness != always same", len(seen) > 1, f"distinct={len(seen)}")

r = client.put("/v1/sessions/s1", headers=H, json={"title": "测试会话", "messages": [
    {"id": "m1", "role": "user", "text": "我最近不太能吃辣"}]})
check("session save", r.json().get("ok"), str(r.json())[:160])
r = client.get("/v1/sessions", headers=H)
check("session list", r.json()["data"]["count"] >= 1)
r = client.get("/v1/sessions/s1", headers=H)
check("session get", r.json()["data"]["title"] == "测试会话")

r = client.get("/v1/audit", headers=H)
items = r.json()["data"]["items"]
check("audit list", len(items) >= 5, f"rows={len(items)}")
acts = sorted({i["action"] for i in items})
print("   actions:", acts)
r = client.get("/v1/audit/stats", headers=H)
print("   stats:", r.json()["data"])

r = client.get("/v1/me/overview", headers=H)
print("   tenant:", r.json()["data"]["tenant_path"], r.json()["data"]["files"])

print("\nRESULT:", "ALL PASS" if ok else "HAS FAILURES")
sys.exit(0 if ok else 1)
