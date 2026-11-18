"""
FINAL_PACKET_SPEC Gate 1 smoke test: dialogues 0-9 for each new teacher.

Run from capstone_pipeline/. Uses the labeller's own build_messages and
LABEL_SCHEMA, checks the request body is call_teacher's byte for byte plus the
reasoning fields, and writes responses to results/diagnostics/final_gate1/.
Never touches data/cache/teacher.
"""
import json, os, sys, time, urllib.request, urllib.error
from pathlib import Path

REPO = Path.cwd()
sys.path.insert(0, str(REPO))
import labeling.label_corpus as L                      # loads .env
from preprocessing.dialogre_parser import load_dialogre, DIALOGRE_RELATIONS
from extractors.llm_extractor import default_base_url

OUT = REPO / "results/diagnostics/final_gate1"
OUT.mkdir(parents=True, exist_ok=True)
ALL = load_dialogre("data/raw/dialogre/train.json", limit=400)
UNITS = ALL[:10]

TEACHERS = {
    "flash": dict(model="gemini-2.5-flash", base=default_base_url("gemini-2.5-flash"),
                  key_env="OPENAI_API_KEY", extra={"reasoning_effort": "none"}, sleep=1.0),
    "gptoss": dict(model="openai/gpt-oss-20b", base="https://api.groq.com/openai/v1",
                   key_env="GROQ_API_KEY",
                   extra={"reasoning_effort": "low", "include_reasoning": False}, sleep=2.0),
}


def base_body(unit, model):
    system, user = L.build_messages(unit)
    return {"model": model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0.0, "max_tokens": 2000,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "relation_labels", "strict": True,
                                                "schema": L.LABEL_SCHEMA}}}


def captured_call_teacher_body(unit, model):
    """The exact bytes L.call_teacher would send, captured without a network call."""
    class Stop(Exception):
        pass
    seen = {}
    real = urllib.request.urlopen
    def fake(req, timeout=None):
        seen["data"] = req.data
        raise Stop()
    urllib.request.urlopen = fake
    try:
        system, user = L.build_messages(unit)
        L.call_teacher(system, user, model, "x", "http://127.0.0.1")
    except Stop:
        pass
    finally:
        urllib.request.urlopen = real
    return seen["data"]


def post(base, key, body):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=data,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {key}",
                                          "User-Agent": "capstone-labeller/1.0"}, method="POST")
    waits = []
    for attempt in range(8):
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                hdr = {k.lower(): v for k, v in resp.headers.items()
                       if k.lower().startswith("x-ratelimit")}
                return resp.status, json.loads(resp.read().decode("utf-8")), hdr, time.time() - t0, waits
        except urllib.error.HTTPError as e:
            txt = e.read().decode("utf-8", "replace")[:600]
            hdr = {k.lower(): v for k, v in e.headers.items()
                   if k.lower().startswith("x-ratelimit") or k.lower() == "retry-after"}
            if e.code == 429 and attempt < 7:
                w = float(hdr.get("retry-after") or 15 * (attempt + 1)) + 1
                waits.append(w)
                print(f"    429, waiting {w:.0f}s")
                time.sleep(w)
                continue
            return e.code, {"error": txt}, hdr, time.time() - t0, waits
    return 0, {"error": "retries exhausted"}, {}, 0.0, waits


def analyse(unit, content):
    n = len(unit.pairs)
    rec = {"n_pairs": n}
    try:
        data = json.loads(content)
        items = data["labels"]
    except Exception:
        rec.update(parse_ok=False)
        return rec
    idxs = [it.get("index") for it in items]
    rels = [it.get("relation") for it in items]
    labels = L.parse_labels(content, n)
    single = [i for i, p in enumerate(unit.pairs) if not p.is_multilabel]
    rec.update(
        parse_ok=True,
        n_items=len(items),
        out_of_set=[r for r in rels if r not in DIALOGRE_RELATIONS],
        duplicate_indices=len(idxs) - len(set(idxs)),
        out_of_range=[i for i in idxs if not (isinstance(i, int) and 0 <= i < n)],
        missing_indices=[i for i in range(n) if i not in set(idxs)],
        labelled=len(labels),
        single_label_pairs=len(single),
        single_labelled=sum(1 for i in single if i in labels),
        single_agree=sum(1 for i in single if labels.get(i) == unit.pairs[i].gold),
        labels={str(i): labels.get(i) for i in range(n)},
    )
    return rec


def run(name):
    cfg = TEACHERS[name]
    key = os.environ.get(cfg["key_env"], "")
    assert key, f"{cfg['key_env']} not set"
    out = {"teacher": name, "model": cfg["model"], "endpoint": cfg["base"],
           "extra_request_fields": cfg["extra"], "prompt_version": L.PROMPT_VERSION,
           "temperature": 0.0, "records": []}
    # byte-for-byte check against call_teacher
    for u in UNITS:
        ref = captured_call_teacher_body(u, cfg["model"])
        assert json.dumps(base_body(u, cfg["model"])).encode("utf-8") == ref, "body differs from call_teacher"
    out["body_matches_call_teacher"] = True
    ks = [int(x) for x in os.environ.get("SMOKE_KS", "").split(",") if x] or list(range(len(UNITS)))
    for k in ks:
        u = UNITS[k]
        body = base_body(u, cfg["model"]); body.update(cfg["extra"])
        if os.environ.get("SMOKE_MAXTOK"):
            body["max_tokens"] = int(os.environ["SMOKE_MAXTOK"])
        status, resp, hdr, secs, waits = post(cfg["base"], key, body)
        rec = {"k": k, "dialogue_id": u.dialogue_id, "status": status, "seconds": round(secs, 2),
               "rate_limit_waits": waits, "ratelimit_headers": hdr}
        if status == 200:
            ch = resp["choices"][0]
            rec.update(usage=resp.get("usage"), finish_reason=ch.get("finish_reason"),
                       message_keys=sorted(ch["message"].keys()),
                       content=ch["message"].get("content"))
            rec.update(analyse(u, ch["message"].get("content") or ""))
        else:
            rec["error"] = resp.get("error")
        out["records"].append(rec)
        print(f"  {name} {k} {u.dialogue_id}: {status} {secs:.1f}s "
              f"usage={rec.get('usage')} labelled={rec.get('labelled')}/{rec.get('n_pairs')} "
              f"oos={rec.get('out_of_set')} err={str(rec.get('error'))[:200] if status != 200 else ''}")
        time.sleep(cfg["sleep"])
    (OUT / f"smoke_{name}{os.environ.get('SMOKE_TAG', '')}.json").write_text(json.dumps(out, indent=2))
    return out


def flash_thinking_control():
    """Dialogue 0 with Flash's default thinking, to show the usage block detects thinking."""
    cfg = TEACHERS["flash"]
    body = base_body(UNITS[0], cfg["model"])
    status, resp, hdr, secs, waits = post(cfg["base"], os.environ[cfg["key_env"]], body)
    rec = {"status": status, "seconds": round(secs, 2), "usage": resp.get("usage"),
           "error": resp.get("error")}
    (OUT / "smoke_flash_thinking_control.json").write_text(json.dumps(rec, indent=2))
    print("  flash default-thinking control:", rec)


if __name__ == "__main__":
    which = sys.argv[1:] or ["flash", "gptoss"]
    if "control" in which:
        flash_thinking_control()
    for name in which:
        if name in TEACHERS:
            run(name)
    # prompt size of all 400, for the full-run estimate
    chars = [sum(len(s) for s in L.build_messages(u)) for u in ALL]
    smoke = [sum(len(s) for s in L.build_messages(u)) for u in UNITS]
    (OUT / "prompt_chars.json").write_text(json.dumps({"all400": sum(chars), "smoke10": sum(smoke),
                                                       "n_pairs_all400": sum(len(u.pairs) for u in ALL),
                                                       "n_pairs_smoke10": sum(len(u.pairs) for u in UNITS)}))
