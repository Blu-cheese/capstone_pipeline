"""
Teacher labeller tests (FINAL_PACKET_SPEC Gate 1 decisions, 18 Nov 2026;
covers the labeller side of spec §3 test 4). No network: urlopen is faked.

  1. Frozen outputs. data/labeled/dialogre_train.json and the Flash-Lite
     cache keep their recorded digests after labelling runs of all three
     teachers; the run's output directory holds a copy of the frozen file,
     and that copy is untouched too. Each teacher writes its own path.
  2. Flash-Lite is read-only: its rebuild from cache equals the frozen rows,
     a cache miss refuses without a network call, write_cache refuses its dir.
  3. Request bytes. Flash-Lite's body is the pre-change body byte for byte;
     new teachers add only their reasoning fields. Every request carries the
     User-Agent; each teacher hits its own endpoint.
  4. Retry rule. At most 3 definitive answers per dialogue, across resumes;
     400s, empty, truncated, unparseable and out-of-set answers count;
     429/5xx/network do not. A dialogue that fails 3 times is cached as
     failed, yields no rows, is counted, and is never re-requested.
  5. Metadata. Every new cache entry records model, endpoint, prompt
     version, temperature, max_tokens and the reasoning setting; reusing an
     entry made under other settings refuses. The manifest covers every file.
  6. PREREG guard per teacher (on sample text): part A with Flash lines only
     unlocks gemini-3.8-flash; gpt-oss needs its own part A2.
  7. Run summary: rejections and cut-off answers counted separately, cost.

Run:  venv/bin/python tests/test_labeller.py
"""

import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.chdir(REPO)

import labeling.label_corpus as L
from preprocessing.dialogre_parser import load_dialogre, DIALOGRE_RELATIONS

# Recorded in results/diagnostics/final_gate1/backup_pre_relabel.txt (18 Nov 2026).
FROZEN_LABELED_SHA256 = "861f403f3cedd79823e8e107e1a487dc0bb98cfcc5a5185c3bc3d0ae43d2a1dc"
FLASH_LITE_CACHE_DIGEST = "dfddab4922bd23028f1d3fb5c74c2c4122b83d3f5f26bb2a57302b54e9e3eb4b"

FLASH, GPTOSS, LITE = "gemini-3.8-flash", "openai/gpt-oss-20b", "gemini-2.5-flash-lite"

_passed, _failed = 0, 0


def check(name, cond, extra=""):
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"PASS  {name}")
    else:
        _failed += 1
        print(f"FAIL  {name}" + (f"  -- {extra}" if extra else ""))


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cache_digest(root: Path) -> str:
    """Same as `cd root && find . -type f | LC_ALL=C sort | xargs shasum -a 256 | shasum -a 256`."""
    rels = sorted("./" + p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    lines = "".join(f"{sha256_file(root / r[2:])}  {r}\n" for r in rels)
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


# ------------------------------------------------------------- fake network

class FakeResp:
    def __init__(self, payload: dict):
        self.status = 200
        self._data = json.dumps(payload).encode("utf-8")
        self.headers = {}

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def n_pairs_in(req) -> int:
    user = json.loads(req.data)["messages"][1]["content"]
    return len(re.findall(r"^  \d+\. x=", user, flags=re.M))


def ok_payload(req, relation="per:friends", finish="stop", content=None):
    n = n_pairs_in(req)
    if content is None:
        content = json.dumps({"labels": [{"index": i, "relation": relation} for i in range(n)]})
    return {"choices": [{"message": {"role": "assistant", "content": content},
                         "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}}


class FakeNet:
    """script(call_number, request) -> ("ok", kwargs) | ("http", code, text, headers)."""

    def __init__(self, script=None):
        self.script = script or (lambda k, req: ("ok", {}))
        self.requests = []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        spec = self.script(len(self.requests) - 1, req)
        if spec[0] == "ok":
            return FakeResp(ok_payload(req, **spec[1]))
        _, code, text, headers = spec
        raise urllib.error.HTTPError(req.full_url, code, "err", headers or {},
                                     io.BytesIO(text.encode("utf-8")))


class Patched:
    """Fake urlopen, no-op sleep, and new-teacher caches redirected to tmp."""

    def __init__(self, net, tmp: Path, lite_cache=None):
        self.net, self.tmp, self.lite_cache = net, tmp, lite_cache

    def __enter__(self):
        self._urlopen, self._sleep = urllib.request.urlopen, L.time.sleep
        urllib.request.urlopen = self.net
        L.time.sleep = lambda s: None
        self._dirs = {m: L.TEACHERS[m]["cache_dir"] for m in L.TEACHERS}
        for m in (FLASH, GPTOSS):
            L.TEACHERS[m]["cache_dir"] = self.tmp / "cache" / L.teacher_slug(m)
        if self.lite_cache is not None:
            L.TEACHERS[LITE]["cache_dir"] = self.lite_cache
        self._env = {k: os.environ.get(k) for k in ("OPENAI_API_KEY", "GROQ_API_KEY")}
        os.environ["OPENAI_API_KEY"] = os.environ["GROQ_API_KEY"] = "test-key"
        return self

    def __exit__(self, *a):
        urllib.request.urlopen, L.time.sleep = self._urlopen, self._sleep
        for m, d in self._dirs.items():
            L.TEACHERS[m]["cache_dir"] = d
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return False


def run(model, tmp, limit=5, out=None):
    return L.label_corpus("train", limit, model, sleep=0, output_dir=out or tmp / "labeled",
                          record_dir=tmp / "records")


def entries(cache_dir: Path):
    return [json.loads(p.read_text()) for p in sorted(Path(cache_dir).glob("*/*.json"))]


# ------------------------------------------------------------------ tests

def test_frozen_outputs_and_paths():
    frozen = REPO / L.FROZEN_LABELED
    check("1 frozen labelled file has its recorded digest (before)",
          sha256_file(frozen) == FROZEN_LABELED_SHA256)
    check("1 Flash-Lite cache has its recorded digest (before)",
          cache_digest(REPO / L.CACHE_DIR) == FLASH_LITE_CACHE_DIGEST)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        out = tmp / "labeled"
        out.mkdir()
        shutil.copy(frozen, out / "dialogre_train.json")
        net = FakeNet()
        with Patched(net, tmp):
            lite_rows = run(LITE, tmp, limit=400, out=out)
            check("2 Flash-Lite rebuild made no network call", len(net.requests) == 0)
            run(FLASH, tmp, out=out)
            run(GPTOSS, tmp, out=out)
        check("1 copy of the frozen file in the output dir untouched by all three runs",
              sha256_file(out / "dialogre_train.json") == FROZEN_LABELED_SHA256)
        for m in (LITE, FLASH, GPTOSS):
            p = out / L.teacher_slug(m) / "dialogre_train.json"
            check(f"1 {m} writes its own path {p.relative_to(tmp)}", p.exists())
        saved = json.loads(frozen.read_text(encoding="utf-8"))
        check("2 Flash-Lite rebuild from cache equals the frozen rows exactly",
              lite_rows == saved, f"{len(lite_rows)} vs {len(saved)}")
        check("1 new-teacher runs wrote nothing into data/cache/teacher",
              cache_digest(REPO / L.CACHE_DIR) == FLASH_LITE_CACHE_DIGEST)

    real_slug = L.teacher_slug
    L.teacher_slug = lambda m: ""
    try:
        L.output_path(FLASH, "train")
        check("1 output_path refuses the frozen file", False, "no error")
    except RuntimeError:
        check("1 output_path refuses the frozen file", True)
    finally:
        L.teacher_slug = real_slug
    try:
        L.write_cache("0" * 64, {"raw": "{}"})
        check("2 write_cache refuses the Flash-Lite cache", False, "no error")
    except RuntimeError:
        check("2 write_cache refuses the Flash-Lite cache", True)


def test_frozen_teacher_read_only():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        net = FakeNet()
        with Patched(net, tmp, lite_cache=tmp / "empty_lite_cache"):
            try:
                run(LITE, tmp, limit=3)
                check("2 Flash-Lite cache miss refuses", False, "no error")
            except SystemExit:
                check("2 Flash-Lite cache miss refuses", True)
        check("2 ... without a network call", len(net.requests) == 0)


def old_body(system, user, model):
    """The request body exactly as call_teacher built it before 18 Nov 2026."""
    return json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": 0.0,
        "max_tokens": 2000,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "relation_labels", "strict": True,
                            "schema": L.LABEL_SCHEMA},
        },
    }).encode("utf-8")


def test_request_bytes():
    units = load_dialogre("data/raw/dialogre/train.json", limit=10)
    same = all(L.request_body(*L.build_messages(u), LITE, L.TEACHERS[LITE]["reasoning"])
               == old_body(*L.build_messages(u), LITE) for u in units)
    check("3 Flash-Lite body is the pre-change body, byte for byte (10 dialogues)", same)
    for m in (FLASH, GPTOSS):
        got = json.loads(L.request_body(*L.build_messages(units[0]), m, L.TEACHERS[m]["reasoning"]))
        base = json.loads(old_body(*L.build_messages(units[0]), m))
        extra = {k: v for k, v in got.items() if k not in base}
        check(f"3 {m}: shared fields identical, only reasoning fields added",
              {k: got[k] for k in base} == base and extra == L.TEACHERS[m]["reasoning"],
              str(extra))
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        net = FakeNet()
        with Patched(net, tmp):
            run(FLASH, tmp, limit=2)
            run(GPTOSS, tmp, limit=2)
            L.call_teacher("s", "  0. x='a' (PER)  y='b' (PER)", LITE, "k", L.GEMINI_BASE)
        check("3 every request sends the User-Agent",
              all(r.get_header("User-agent") == L.USER_AGENT for r in net.requests),
              str([r.get_header("User-agent") for r in net.requests]))
        hosts = [r.full_url for r in net.requests[:4]]
        check("3 3.8 Flash calls Gemini's endpoint",
              all(h.startswith(L.GEMINI_BASE) for h in hosts[:2]), str(hosts))
        check("3 gpt-oss calls Groq's endpoint",
              all(h.startswith(L.GROQ_BASE) for h in hosts[2:4]), str(hosts))


def enum_400():
    return ("http", 400, '{"error":{"message":"jsonschema: /labels/2/relation: value must be one of ...",'
                         '"code":"json_validate_failed"}}', {})


def test_retry_rule():
    units = load_dialogre("data/raw/dialogre/train.json", limit=2)
    # dialogue 0: 400, empty, ok -> ok after 3; dialogue 1: ok first time
    plan = {0: enum_400(), 1: ("ok", {"content": ""}), 2: ("ok", {})}
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        net = FakeNet(lambda k, req: plan.get(k, ("ok", {})))
        with Patched(net, tmp):
            rows = run(GPTOSS, tmp, limit=2)
            cdir = L.TEACHERS[GPTOSS]["cache_dir"]
            e0 = L.read_cache(L.cache_key(units[0], GPTOSS), cdir)
            check("4 400 then empty then ok: cached ok after 3 attempts",
                  e0["status"] == "ok" and [a["outcome"] for a in e0["attempts"]] == ["http_400", "empty", "ok"],
                  str([a["outcome"] for a in e0["attempts"]]))
            check("4 the 400's error text is kept in full in the attempt record",
                  "json_validate_failed" in (e0["attempts"][0].get("error") or ""))
            log = [json.loads(l) for l in L.attempts_log(L.TEACHERS[GPTOSS]).read_text().splitlines()]
            check("4 attempt log has every attempt (3 + 1)", len(log) == 4, str(len(log)))
            check("4 rows built from ok dialogues", len(rows) > 0)

    # all three fail -> failed entry, no rows, counted, never re-requested
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        net = FakeNet(lambda k, req: enum_400() if n_pairs_in(req) == len(units[0].pairs) else ("ok", {}))
        with Patched(net, tmp):
            rows = run(GPTOSS, tmp, limit=2)
            calls = len(net.requests)
            cdir = L.TEACHERS[GPTOSS]["cache_dir"]
            e0 = L.read_cache(L.cache_key(units[0], GPTOSS), cdir)
            check("4 three failures: cached as failed with 3 attempts",
                  e0["status"] == "failed" and e0["raw"] is None and len(e0["attempts"]) == 3)
            check("4 failed dialogue contributes no rows",
                  all(r["dialogue_id"] != units[0].dialogue_id for r in rows))
            summ = json.loads((tmp / "records" / "openai__gpt-oss-20b_train_summary.json").read_text())
            check("4 summary counts the failed dialogue",
                  summ["failed_dialogues"] == [units[0].dialogue_id]
                  and summ["attempt_outcomes"].get("http_400") == 3, str(summ["attempt_outcomes"]))
            rc = summ["recap_counts"]
            check("7 summary: 3 rejections (by status 400), 0 cut-off, 1 dialogue retried",
                  rc["rejections"] == 3 and rc["rejections_by_status"] == {"http_400": 3}
                  and rc["cut_off_answers"] == 0 and rc["dialogues_needing_retry"] == 1
                  and rc["attempts_total"] == 4 and rc["answers_ok"] == 1, str(rc))
            # 1 ok answer with usage prompt 100, total 110 -> 100*0.075/1e6 + 10*0.30/1e6
            check("7 summary: cost from prompt and billed output tokens at the teacher's price",
                  summ["tokens"] == {"prompt": 100, "output_billed": 10, "thinking_or_reasoning": 0}
                  and abs(summ["cost_estimate_usd"] - round(100 * 0.075e-6 + 10 * 0.30e-6, 4)) < 1e-12,
                  str((summ["tokens"], summ["cost_estimate_usd"])))
            run(GPTOSS, tmp, limit=2)
            check("4 rerun does not re-request a failed dialogue", len(net.requests) == calls)

    # transport errors are not attempts; an interrupted dialogue resumes its budget
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        net = FakeNet(lambda k, req: ("http", 429, "rate", {"retry-after": "0"}))
        with Patched(net, tmp):
            run(GPTOSS, tmp, limit=1)
            cdir = L.TEACHERS[GPTOSS]["cache_dir"]
            check("4 429s past the backoff: dialogue deferred, not cached",
                  L.read_cache(L.cache_key(units[0], GPTOSS), cdir) is None)
            check("4 ... and not counted as an attempt",
                  L.prior_attempts(L.TEACHERS[GPTOSS], L.cache_key(units[0], GPTOSS)) == [])
            key = L.cache_key(units[0], GPTOSS)
            for a in (1, 2):
                L.log_attempt(L.TEACHERS[GPTOSS], {"key": key, "dialogue_id": units[0].dialogue_id,
                                                   "attempt": a, "outcome": "empty"})
            net.script = lambda k, req: enum_400()
            before = len(net.requests)
            run(GPTOSS, tmp, limit=1)
            e0 = L.read_cache(key, cdir)
            check("4 two logged failures + one more = 3, then failed (one new call)",
                  len(net.requests) - before == 1 and e0["status"] == "failed"
                  and len(e0["attempts"]) == 3)

    # truncated, unparseable and out-of-set answers count as failed attempts
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        bad = {0: ("ok", {"finish": "length"}), 1: ("ok", {"content": "not json"}),
               2: ("ok", {"relation": "per:made_up"})}
        net = FakeNet(lambda k, req: bad.get(k, ("ok", {})))
        with Patched(net, tmp):
            run(FLASH, tmp, limit=1)
            e0 = L.read_cache(L.cache_key(units[0], FLASH), L.TEACHERS[FLASH]["cache_dir"])
            check("4 truncated / unparseable / out-of-set each count as an attempt",
                  [a["outcome"] for a in e0["attempts"]] == ["truncated", "unparseable", "out_of_set"]
                  and e0["status"] == "failed", str([a["outcome"] for a in e0["attempts"]]))
            rc = json.loads((tmp / "records" / "gemini-3.8-flash_train_summary.json").read_text())["recap_counts"]
            check("7 summary: cut-off, unparseable and out-of-set counted apart from rejections",
                  rc["cut_off_answers"] == 1 and rc["unparseable_answers"] == 1
                  and rc["out_of_set_answers"] == 1 and rc["rejections"] == 0, str(rc))


def test_metadata_and_manifest():
    want = {FLASH: ({"extra_body": {"google": {"thinking_config": {"thinking_level": "low"}}}},
                    "thinking_level=low", L.GEMINI_BASE),
            GPTOSS: ({"reasoning_effort": "low", "include_reasoning": False},
                     "reasoning_effort=low", L.GROQ_BASE)}
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        with Patched(FakeNet(), tmp):
            for m, (reasoning, setting, endpoint) in want.items():
                run(m, tmp, limit=4)
                es = entries(L.TEACHERS[m]["cache_dir"])
                check(f"5 {m}: every entry records its reasoning setting ({setting})",
                      len(es) == 4 and all(e["reasoning"] == reasoning
                                           and e["reasoning_setting"] == setting for e in es))
                check(f"5 {m}: every entry records model, endpoint, prompt, temperature, max_tokens",
                      all(e["model"] == m and e["endpoint"] == endpoint
                          and e["prompt_version"] == L.PROMPT_VERSION
                          and e["temperature"] == 0.0 and e["max_tokens"] == 2000 for e in es))
                check(f"5 {m}: no cached label outside the 37 relations",
                      all(it["relation"] in DIALOGRE_RELATIONS
                          for e in es for it in json.loads(e["raw"])["labels"]))
                man = (tmp / "records" / f"{L.teacher_slug(m)}.sha256").read_text().splitlines()
                files = sorted(p for p in Path(L.TEACHERS[m]["cache_dir"]).rglob("*") if p.is_file())
                check(f"5 {m}: manifest covers every cache file, attempt log included",
                      len(man) == len(files) == 5 and all(
                          line.split("  ", 1)[0] == sha256_file(Path(line.split("  ", 1)[1]))
                          for line in man))
            # an entry made under other settings is refused on reuse
            p = sorted(Path(L.TEACHERS[FLASH]["cache_dir"]).glob("*/*.json"))[0]
            e = json.loads(p.read_text())
            e["reasoning"] = {"extra_body": {"google": {"thinking_config": {"thinking_level": "high"}}}}
            p.write_text(json.dumps(e))
            try:
                run(FLASH, tmp, limit=4)
                check("5 reuse of an entry made under other settings refuses", False, "no error")
            except SystemExit:
                check("5 reuse of an entry made under other settings refuses", True)


def test_prereg_guard():
    part_a = ("## Final packet, part A: teachers (written 2026-11-18, after Gate 1, before relabelling)\n\n"
              "18. Collapse: gemini-3.8-flash ratio at least 3.0.\n\n"
              "19. Error rate: gemini-3.8-flash between 0.20 and 0.35.\n\n"
              "20. Rowset size: |I_flash| between 800 and 1,100.\n")
    part_a2 = ("## Final packet, part A2: gpt-oss (written 2026-11-25, before its relabel)\n\n"
               "18b. Collapse: gpt-oss ratio at least 3.0.\n")
    part_b = "## Final packet, part B: runs (written YYYY-MM-DD)\n\n21. ____\n"
    rq3 = "# PREREG\n\n## RQ3 predictions\n\nrq3-scoring:\n  line11 = lower\n\n"
    good = rq3 + part_a + "\n" + part_b
    check("6 part A with Flash lines only passes (part B blanks don't matter)",
          L.part_a_ready(good) == (True, ""), str(L.part_a_ready(good)))
    check("6 part A guard refuses when the section is missing",
          not L.part_a_ready(rq3)[0])
    check("6 part A guard refuses blanks in part A",
          not L.part_a_ready(good.replace("at least 3.0", "at least ____"))[0])
    check("6 part A guard refuses an undated part A",
          not L.part_a_ready(good.replace("2026-11-18", "YYYY-MM-DD"))[0])
    check("6 part A guard refuses a missing line 19",
          not L.part_a_ready(good.replace("19. Error", "Error"))[0])
    check("6 a part A2 heading alone does not satisfy part A",
          not L.part_a_ready(rq3 + part_a2)[0])
    check("6 gpt-oss: part A alone does not satisfy part A2",
          not L.part_a2_ready(good)[0])
    with_a2 = rq3 + part_a + "\n" + part_a2
    check("6 gpt-oss: committed part A2 with a numbered line passes",
          L.part_a2_ready(with_a2) == (True, ""), str(L.part_a2_ready(with_a2)))
    check("6 gpt-oss: part A2 with blanks refuses",
          not L.part_a2_ready(with_a2.replace("at least 3.0.\n", "at least ____.\n"))[0])
    check("6 gpt-oss: part A2 with no numbered prediction refuses",
          not L.part_a2_ready(rq3 + "## Final packet, part A2: gpt-oss (written 2026-11-25)\n\nTBD\n")[0])
    check("6 each new teacher names its section: Flash part A, gpt-oss part A2",
          L.TEACHERS[FLASH]["prereg"] == "A" and L.TEACHERS[GPTOSS]["prereg"] == "A2")
    check("6 the frozen teacher may not relabel", not L.relabel_allowed(LITE)[0])
    for m in (FLASH, GPTOSS):
        ok, why = L.relabel_allowed(m)
        check(f"6 relabel_allowed({m}) reads PREREG.md at HEAD without error", isinstance(ok, bool), why)


if __name__ == "__main__":
    test_frozen_outputs_and_paths()
    test_frozen_teacher_read_only()
    test_request_bytes()
    test_retry_rule()
    test_metadata_and_manifest()
    test_prereg_guard()
    check("1 frozen labelled file has its recorded digest (after all tests)",
          sha256_file(REPO / L.FROZEN_LABELED) == FROZEN_LABELED_SHA256)
    check("1 Flash-Lite cache has its recorded digest (after all tests)",
          cache_digest(REPO / L.CACHE_DIR) == FLASH_LITE_CACHE_DIGEST)
    print(f"\n{_passed} passed, {_failed} failed")
    sys.exit(1 if _failed else 0)
