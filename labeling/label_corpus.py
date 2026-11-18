"""
Teacher labelling at scale (METHOD_A_SPEC Phase 1; FINAL_PACKET_SPEC §1.4).

An LLM teacher classifies the relation for each annotated entity pair in a
DialogRE dialogue. Those teacher labels - NOT the gold labels - are what the
continual student trains on. Gold is retained alongside purely to measure
teacher quality, which is the student's accuracy ceiling.

Design notes:

  * One API call per DIALOGUE, not per pair. Dialogues average 5.6 annotated
    pairs, so this is a ~5.6x reduction against a rate-limited quota with no
    loss of context - the model sees the same dialogue either way.

  * Disk cache is mandatory and keyed on
    sha256(dialogue_text + pair list + model + PROMPT_VERSION).
    Bump PROMPT_VERSION whenever the prompt changes, or you will silently
    reuse labels produced by a different instruction.

  * Resumable: killing and restarting re-requests nothing already cached.

  * Teachers are registered in TEACHERS (final packet, Gate 1 decisions of
    18 Nov 2026). Every teacher gets the same prompt, schema, temperature and
    max_tokens; only the model, endpoint and reasoning fields differ.
    Flash-Lite is the frozen teacher: its cache (data/cache/teacher) and its
    labelled file (data/labeled/dialogre_train.json) are read-only here. Each
    new teacher has its own cache (data/cache/teacher_cache/<slug>/), its own
    output (data/labeled/<slug>/), an append-only attempt log, and a retry
    rule: at most `max_attempts` answers per dialogue, after which the
    dialogue stays unlabelled (excluded like an abstention, counted in the
    summary). 429s, 5xx and network errors are transport, not attempts.

Usage:
    venv/bin/python -m labeling.label_corpus --limit 400 --dry-run
    venv/bin/python -m labeling.label_corpus --model gemini-3.8-flash --limit 400
    venv/bin/python -m labeling.label_corpus --model openai/gpt-oss-20b --limit 400
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.env import load_env
load_env()

from preprocessing.dialogre_parser import (
    load_dialogre, DialogueUnit, DIALOGRE_RELATIONS,
)
from extractors.llm_extractor import default_base_url, DEFAULT_MODEL, GEMINI_BASE

REPO = Path(__file__).resolve().parent.parent

# Bump on any prompt change - the cache key depends on it.
PROMPT_VERSION = "v2"

CACHE_DIR = Path("data/cache/teacher")            # Flash-Lite, frozen
TEACHER_CACHE_ROOT = Path("data/cache/teacher_cache")
OUTPUT_DIR = Path("data/labeled")
RECORD_DIR = Path("results/teacher_caches")       # committed: summaries + cache manifests
GROQ_BASE = "https://api.groq.com/openai/v1"

# Groq sits behind Cloudflare, which rejects urllib's default User-Agent
# (403, error code 1010). Sent to every endpoint; it is a header, so request
# bodies are unchanged.
USER_AGENT = "capstone-labeller/1.0"

# The labelled file every frozen feature row lines up with. Nothing here may
# write it (FINAL_PACKET_SPEC Gate 1 decisions).
FROZEN_LABELED = OUTPUT_DIR / "dialogre_train.json"

TEACHERS: Dict[str, dict] = {
    # The frozen teacher. No reasoning fields, so the request body is byte for
    # byte what produced the cache. Read-only: a cache miss is an error. Its
    # cache was built with no retry rule (deviation 20); max_attempts is moot.
    "gemini-2.5-flash-lite": dict(
        endpoint=GEMINI_BASE, key_env="OPENAI_API_KEY", reasoning={},
        reasoning_setting="none (Flash-Lite does not think by default)",
        cache_dir=CACHE_DIR, max_attempts=1, frozen=True, prereg=None, price=None),
    # Replaces gemini-2.5-flash, which is closed to this account (404). Thinking
    # can't be turned off on 3.x; `minimal` is rejected by 3.8 Flash, so it runs
    # at `low`, the lowest level it accepts (Gate 1 follow-up, 18 Nov).
    "gemini-3.8-flash": dict(
        endpoint=GEMINI_BASE, key_env="OPENAI_API_KEY",
        reasoning={"extra_body": {"google": {"thinking_config": {"thinking_level": "low"}}}},
        reasoning_setting="thinking_level=low",
        cache_dir=TEACHER_CACHE_ROOT / "gemini-3.8-flash", max_attempts=3, frozen=False,
        prereg="A",           # primary extra teacher: PREREG part A gates it
        price=dict(input=0.75, output=3.75,
                   note="USD per 1M tokens, Gemini API paid tier through 2026-12-31 "
                        "(doubles 2027-01-01); output includes thinking")),
    # Strict mode on Groq is not constrained decoding: an out-of-enum answer
    # comes back as a 400. Retried, at most 3 attempts (Gate 1 decision 2).
    "openai/gpt-oss-20b": dict(
        endpoint=GROQ_BASE, key_env="GROQ_API_KEY",
        reasoning={"reasoning_effort": "low", "include_reasoning": False},
        reasoning_setting="reasoning_effort=low",
        cache_dir=TEACHER_CACHE_ROOT / "openai__gpt-oss-20b", max_attempts=3, frozen=False,
        prereg="A2",          # secondary: its own PREREG part A2 gates it
        price=dict(input=0.075, output=0.30,
                   note="USD per 1M tokens, Groq Developer plan; output includes reasoning")),
}


SYSTEM_PROMPT = """You are a relation classifier for multi-party dialogue.

You are given a dialogue and a list of entity pairs appearing in it. For EACH
pair, decide which single relation holds between argument x and argument y,
reading the relation as "x is the <relation> of y" where applicable.

You MUST choose exactly one label per pair, verbatim, from this list:
{relations}

Work through these checks IN ORDER and take the first that applies:

1. SAME PERSON? If x and y are two ways of referring to the same individual
   - nickname, first name vs full name, surname, or a form of address
   ("Chandler" / "Chandler Bing" / "Mr. Bing") - answer
   `per:alternate_names`. Check this FIRST; it is the single most common
   relation in this corpus and is easy to miss.

2. FAMILY OR ROMANCE? Use the specific kinship or romantic label:
   `per:spouse`, `per:parents` (x is the PARENT of y), `per:children`
   (x is the CHILD of y), `per:siblings`, `per:other_family`,
   `per:girl/boyfriend`, `per:dates`.

3. STRUCTURED TIE? Use `per:friends`, `per:roommate`, `per:neighbor`,
   `per:boss` (x is the BOSS of y), `per:subordinate`, `per:client`,
   `per:employee_or_member_of`, `per:alumni`, `per:schools_attended`,
   `per:works`, `per:title`, `per:age`, `per:pet`, or a place/origin
   relation, whenever the dialogue supports one.

4. EXPRESSED FEELING? If a speaker voices liking, admiration, affection or
   praise toward the other, answer `per:positive_impression`. Dislike,
   irritation, contempt or criticism -> `per:negative_impression`. These are
   COMMON in this corpus - do not skip them just because a social tie also
   exists; use the impression label when the feeling is what the dialogue
   actually conveys.

5. NO EVIDENCE? Answer `unanswerable`.

CRITICAL - `per:acquaintance` is RARE. It appears in well under 1% of cases.
It means only "these two know each other and NONE of the above applies".
NEVER use it because you are unsure or because the relation is ambiguous.
If you are hesitating between `per:acquaintance` and something specific,
choose the specific one; if there is genuinely no evidence, choose
`unanswerable`. Treat any urge to answer `per:acquaintance` as a signal that
you have not worked through checks 1-4 carefully enough.

Direction matters throughout: read every label as "x is the <relation> of y".
Base decisions only on the dialogue, not outside knowledge of the characters.

Return ONLY a JSON object mapping each pair's index to its label:
{{"labels": [{{"index": 0, "relation": "per:friends"}}, ...]}}
Include every index exactly once."""


USER_TEMPLATE = """Dialogue:
---
{dialogue}
---

Entity pairs to classify:
{pairs}

Return the JSON object with one label per index."""


def build_messages(unit: DialogueUnit) -> tuple:
    pair_lines = "\n".join(
        f"  {i}. x={p.x!r} ({p.x_type})  y={p.y!r} ({p.y_type})"
        for i, p in enumerate(unit.pairs)
    )
    return (
        SYSTEM_PROMPT.format(relations=", ".join(DIALOGRE_RELATIONS)),
        USER_TEMPLATE.format(dialogue=unit.text, pairs=pair_lines),
    )


def cache_key(unit: DialogueUnit, model: str) -> str:
    payload = "\n".join([
        unit.text,
        "|".join(f"{p.x}::{p.y}" for p in unit.pairs),
        model,
        PROMPT_VERSION,
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def cache_path(key: str, cache_dir: Path = CACHE_DIR) -> Path:
    # Shard by first two hex chars so no directory holds thousands of files.
    return cache_dir / key[:2] / f"{key}.json"


def read_cache(key: str, cache_dir: Path = CACHE_DIR) -> Optional[dict]:
    p = cache_path(key, cache_dir)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None  # corrupt entry - re-request rather than crash


def write_cache(key: str, value: dict, cache_dir: Path = CACHE_DIR) -> None:
    if Path(cache_dir).resolve() == (REPO / CACHE_DIR).resolve():
        raise RuntimeError("the Flash-Lite cache (data/cache/teacher) is frozen")
    p = cache_path(key, cache_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2), encoding="utf-8")


# The label schema. Enums make the teacher physically unable to emit a class
# outside the DialogRE label space, which is what keeps the student's 37-way
# head well-defined. (True on Gemini. Groq's strict mode validates after
# generation instead and answers 400 on a violation; see TEACHERS.)
LABEL_SCHEMA = {
    "type": "object",
    "properties": {
        "labels": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "relation": {"type": "string", "enum": DIALOGRE_RELATIONS},
                },
                "required": ["index", "relation"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["labels"],
    "additionalProperties": False,
}


def teacher_slug(model: str) -> str:
    return model.replace("/", "__")


def teacher_config(model: str) -> dict:
    if model not in TEACHERS:
        raise SystemExit(f"unregistered teacher {model!r}; registered: {sorted(TEACHERS)}")
    return TEACHERS[model]


def request_body(system: str, user: str, model: str, extra: Optional[dict] = None) -> bytes:
    """The exact request bytes. `extra` (a teacher's reasoning fields) is appended
    after the shared fields; with none, the body is the one that built the
    Flash-Lite cache."""
    fields = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": 0.0,
        "max_tokens": 2000,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "relation_labels", "strict": True,
                            "schema": LABEL_SCHEMA},
        },
    }
    fields.update(extra or {})
    body = json.dumps(fields).encode("utf-8")
    return body


class TransportError(RuntimeError):
    """429 / 5xx / network failure that outlasted the backoff. Not an attempt."""


TRANSIENT = {429, 500, 502, 503, 504}


def post_chat(body: bytes, api_key: str, base_url: str, max_retries: int = 5,
              timeout: int = 180) -> dict:
    """POST one chat completion. Transient failures back off and retry; any
    other HTTP status is returned as a definitive answer.
    Returns {"status": int, "response": dict} or {"status": int, "error": str}."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json",
               "Authorization": f"Bearer {api_key}",
               "User-Agent": USER_AGENT}
    last = "max retries exhausted"
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                try:
                    return {"status": resp.status, "response": json.loads(raw)}
                except json.JSONDecodeError:
                    return {"status": resp.status, "error": "non-JSON response body: " + raw[:500]}
        except urllib.error.HTTPError as e:
            text = e.read().decode("utf-8", "replace")[:3000]
            if e.code not in TRANSIENT:
                return {"status": e.code, "error": text}
            last = f"HTTP {e.code}: {text[:300]}"
            if attempt < max_retries - 1:
                wait = 5 * (2 ** attempt)
                try:
                    ra = e.headers.get("retry-after") if e.headers else None
                    wait = float(ra) + 1 if ra else wait
                except (TypeError, ValueError):
                    pass
                print(f"    [HTTP {e.code}] waiting {wait:.0f}s")
                time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = f"network: {e}"
            if attempt < max_retries - 1:
                time.sleep(5)
    raise TransportError(last)


def call_teacher(system: str, user: str, model: str, api_key: str,
                 base_url: str, max_retries: int = 5, extra: Optional[dict] = None) -> str:
    """Single chat-completion call; returns the message content, raises on a non-200."""
    res = post_chat(request_body(system, user, model, extra), api_key, base_url, max_retries)
    if res["status"] != 200 or "response" not in res:
        raise RuntimeError(f"HTTP {res['status']}: {res.get('error', '')[:300]}")
    return res["response"]["choices"][0]["message"]["content"]


def _json_object(raw: str):
    text = raw.strip()
    if text.startswith("```"):
        text = "\n".join(l for l in text.splitlines() if not l.strip().startswith("```"))
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def parse_labels(raw: str, n_pairs: int) -> Dict[int, str]:
    """Map pair index -> teacher relation, ignoring malformed entries."""
    data = _json_object(raw)
    if not isinstance(data, dict):
        return {}

    out: Dict[int, str] = {}
    for item in data.get("labels", []):
        try:
            idx = int(item["index"])
            rel = str(item["relation"]).strip()
        except (KeyError, ValueError, TypeError):
            continue
        if 0 <= idx < n_pairs and rel in DIALOGRE_RELATIONS:
            out[idx] = rel
    return out


def answer_checks(raw: str, n_pairs: int) -> Optional[dict]:
    """What parse_labels would silently drop, made visible. None if unparseable."""
    data = _json_object(raw)
    if not isinstance(data, dict) or not isinstance(data.get("labels"), list):
        return None
    idxs, rels = [], []
    for item in data["labels"]:
        if isinstance(item, dict):
            idxs.append(item.get("index"))
            rels.append(item.get("relation"))
    valid = {i for i in idxs if isinstance(i, int) and 0 <= i < n_pairs}
    return {"n_items": len(data["labels"]),
            "out_of_set": [r for r in rels if r not in DIALOGRE_RELATIONS],
            "duplicate_indices": len(idxs) - len(set(map(str, idxs))),
            "out_of_range": [i for i in idxs if not (isinstance(i, int) and 0 <= i < n_pairs)],
            "missing_indices": [i for i in range(n_pairs) if i not in valid]}


def judge_attempt(res: dict, n_pairs: int) -> Tuple[str, dict]:
    """Classify one definitive answer: ("ok", info) or (failure kind, info).
    Failures: http_<code>, malformed_response, empty, truncated, unparseable,
    out_of_set. Missing or duplicate indices are not failures: a skipped pair is
    an abstention, as with Flash-Lite."""
    info = {"status": res["status"]}
    if res["status"] != 200 or "response" not in res:
        info["error"] = res.get("error")
        return f"http_{res['status']}", info
    try:
        choice = res["response"]["choices"][0]
        content = choice["message"].get("content")
    except (KeyError, IndexError, TypeError, AttributeError):
        info["error"] = json.dumps(res.get("response"))[:500]
        return "malformed_response", info
    info.update(finish_reason=choice.get("finish_reason"), usage=res["response"].get("usage"),
                content=content)
    if not content or not content.strip():
        return "empty", info
    if choice.get("finish_reason") == "length":
        return "truncated", info
    checks = answer_checks(content, n_pairs)
    info["checks"] = checks
    if checks is None:
        return "unparseable", info
    if checks["out_of_set"]:
        return "out_of_set", info
    return "ok", info


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def entry_settings(model: str, cfg: dict) -> dict:
    """The settings every new-teacher cache entry records, read off the bytes sent."""
    sent = json.loads(request_body("", "", model, cfg["reasoning"]))
    return {"model": model, "prompt_version": PROMPT_VERSION, "endpoint": cfg["endpoint"],
            "temperature": sent["temperature"], "max_tokens": sent["max_tokens"],
            "reasoning": {k: sent[k] for k in cfg["reasoning"]},
            "reasoning_setting": cfg["reasoning_setting"]}


def check_entry(entry: dict, settings: dict, where: str) -> None:
    """Refuse to reuse an entry produced under different settings."""
    bad = {k: (entry.get(k), v) for k, v in settings.items() if entry.get(k) != v}
    if bad:
        raise SystemExit(f"cache entry {where} was made with different settings "
                         f"(found, expected): {bad}")


def attempts_log(cfg: dict) -> Path:
    return Path(cfg["cache_dir"]) / "attempts.jsonl"


def prior_attempts(cfg: dict, key: str) -> List[dict]:
    p = attempts_log(cfg)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("key") == key and rec.get("outcome") != "transport":
                out.append(rec)
    return out


def log_attempt(cfg: dict, rec: dict) -> None:
    p = attempts_log(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def request_dialogue(unit: DialogueUnit, model: str, cfg: dict, api_key: str,
                     key: str, settings: dict, sleep: float = 0.0) -> dict:
    """Ask the teacher, up to cfg['max_attempts'] definitive answers in total for
    this dialogue (counting attempts logged by earlier, interrupted runs). Returns
    the cache entry, status "ok" or "failed". Raises TransportError, leaving the
    dialogue uncached and resumable."""
    system, user = build_messages(unit)
    body = request_body(system, user, model, cfg["reasoning"])
    n = len(unit.pairs)
    attempts = prior_attempts(cfg, key)
    while len(attempts) < cfg["max_attempts"]:
        try:
            res = post_chat(body, api_key, cfg["endpoint"])
        except TransportError as exc:
            log_attempt(cfg, {"key": key, "dialogue_id": unit.dialogue_id, "outcome": "transport",
                              "error": str(exc)[:500], "utc": _utc()})
            raise
        outcome, info = judge_attempt(res, n)
        rec = {"key": key, "dialogue_id": unit.dialogue_id, "attempt": len(attempts) + 1,
               "outcome": outcome, "utc": _utc(),
               **{k: v for k, v in info.items() if k != "content"}}
        if outcome != "ok":
            rec["content"] = info.get("content")
        log_attempt(cfg, rec)
        attempts.append(rec)
        if outcome != "ok":
            print(f"    [{outcome}] {unit.dialogue_id} attempt {rec['attempt']}/{cfg['max_attempts']}"
                  + (f": {str(info.get('error'))[:200]}" if info.get("error") else ""))
        if sleep:
            time.sleep(sleep)
        if outcome == "ok":
            return {"raw": info["content"], "status": "ok", **settings,
                    "dialogue_id": unit.dialogue_id, "n_pairs": n,
                    "finish_reason": info.get("finish_reason"), "usage": info.get("usage"),
                    "checks": info.get("checks"), "attempts": attempts,
                    "labeller_git": _git_head(), "created_utc": _utc()}
    return {"raw": None, "status": "failed", **settings,
            "dialogue_id": unit.dialogue_id, "n_pairs": n, "attempts": attempts,
            "labeller_git": _git_head(), "created_utc": _utc()}


def output_path(model: str, split: str, output_dir: Path = OUTPUT_DIR) -> Path:
    """Each teacher writes under its own directory, never to the frozen file."""
    p = Path(output_dir) / teacher_slug(model) / f"dialogre_{split}.json"
    frozen = {(REPO / FROZEN_LABELED).resolve(),
              (Path(output_dir) / f"dialogre_{split}.json").resolve()}
    if p.resolve() in frozen:
        raise RuntimeError(f"refusing to write {p}: that is the frozen labelled file")
    return p


def write_manifest(cfg: dict, model: str, record_dir: Path = RECORD_DIR) -> Path:
    """sha256 of every file in a teacher's cache, `shasum -a 256 -c` format,
    paths relative to the repo root."""
    root = Path(cfg["cache_dir"])
    lines = []
    for p in sorted(root.rglob("*"), key=lambda q: q.as_posix()):
        if p.is_file():
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.as_posix()}")
    out = Path(record_dir) / f"{teacher_slug(model)}.sha256"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def label_corpus(split: str = "train", limit: Optional[int] = None,
                 model: str = "", sleep: float = 1.0,
                 dry_run: bool = False, output_dir: Path = OUTPUT_DIR,
                 record_dir: Path = RECORD_DIR) -> List[dict]:
    model = model or os.getenv("LLM_MODEL") or DEFAULT_MODEL
    cfg = teacher_config(model)
    api_key = os.getenv(cfg["key_env"], "")
    cache_dir = Path(cfg["cache_dir"])
    settings = entry_settings(model, cfg)

    if not api_key and not dry_run and not cfg["frozen"]:
        raise SystemExit(f"{cfg['key_env']} not set (check .env)")

    units = load_dialogre(f"data/raw/dialogre/{split}.json", limit=limit)
    out_path = output_path(model, split, output_dir)

    total_pairs = sum(len(u.pairs) for u in units)
    cached = sum(1 for u in units if read_cache(cache_key(u, model), cache_dir))
    print(f"\n{len(units)} dialogues / {total_pairs} pairs | "
          f"cache hits {cached}/{len(units)} | to request: {len(units)-cached}")
    print(f"model={model}  endpoint={cfg['endpoint']}  prompt={PROMPT_VERSION}  "
          f"reasoning={cfg['reasoning_setting']}  max_attempts={cfg['max_attempts']}")
    print(f"cache={cache_dir}  output={out_path}\n")

    if dry_run:
        print("[dry-run] no API calls made")
        return []
    if cfg["frozen"] and cached < len(units):
        raise SystemExit(f"{model} is the frozen teacher: {len(units) - cached} cache misses, "
                         f"and its cache is read-only")

    rows: List[dict] = []
    hits = misses = deferred = 0
    failed_dialogues: List[str] = []
    multilabel_dropped = unlabelled_pairs = 0
    t0 = time.time()

    for n, unit in enumerate(units, 1):
        key = cache_key(unit, model)
        entry = read_cache(key, cache_dir)

        if entry is not None:
            hits += 1
            if not cfg["frozen"]:
                check_entry(entry, settings, cache_path(key, cache_dir).as_posix())
        else:
            try:
                entry = request_dialogue(unit, model, cfg, api_key, key, settings, sleep)
            except TransportError as exc:
                deferred += 1
                print(f"  [DEFERRED] {unit.dialogue_id}: {str(exc)[:160]} (rerun to resume)")
                continue
            write_cache(key, entry, cache_dir)
            misses += 1

        if entry.get("status", "ok") != "ok":
            failed_dialogues.append(unit.dialogue_id)
            continue

        labels = parse_labels(entry["raw"], len(unit.pairs))
        for i, pair in enumerate(unit.pairs):
            teacher = labels.get(i)
            if teacher is None:
                unlabelled_pairs += 1
                continue

            # Multi-label pairs are DROPPED, not collapsed to the first gold
            # relation (V2 global config). "First" is annotation order, not
            # salience. Note the filter is applied HERE, when building rows -
            # not when loading the corpus - so the teacher still sees every
            # pair in context and the cache key is unchanged. Filtering at
            # load time would alter the key and force a full re-request.
            if pair.is_multilabel:
                multilabel_dropped += 1
                continue
            rows.append({
                "dialogue_id": unit.dialogue_id,
                "window_text": unit.text,
                "subject": pair.x, "subject_type": pair.x_type,
                "object": pair.y, "object_type": pair.y_type,
                "relation": teacher,          # teacher label - student trains on this
                "gold_relation": pair.gold,   # human label - evaluation only
                "gold_relations": pair.gold_relations,
                "teacher_correct": teacher in pair.gold_relations,
                "source_meeting": unit.dialogue_id,
            })

        if n % 25 == 0 or n == len(units):
            rate = n / max(time.time() - t0, 1e-6) * 60
            print(f"  {n}/{len(units)} dialogues | {len(rows)} labelled pairs | "
                  f"hits={hits} new={misses} failed={len(failed_dialogues)} "
                  f"deferred={deferred} | {rate:.0f} dlg/min")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    if not cfg["frozen"]:
        summary = run_summary(model, cfg, split, limit, units, rows, hits, misses, deferred,
                              failed_dialogues, unlabelled_pairs, multilabel_dropped)
        Path(record_dir).mkdir(parents=True, exist_ok=True)
        (Path(record_dir) / f"{teacher_slug(model)}_{split}_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        manifest = write_manifest(cfg, model, record_dir)
        print(f"summary and cache manifest -> {record_dir}/ ({manifest.name})")
        print(f"recap: {json.dumps(summary['recap_counts'])}")
        print(f"failed dialogues: {summary['failed_dialogues']}  tokens: {summary['tokens']}  "
              f"cost ~US${summary['cost_estimate_usd']}")

    _report(rows, out_path, hits, misses, len(failed_dialogues), multilabel_dropped)
    if deferred:
        print(f"\n{deferred} dialogues deferred on transport errors: rerun the same command")
    return rows


def run_summary(model, cfg, split, limit, units, rows, hits, misses, deferred,
                failed_dialogues, unlabelled_pairs, multilabel_dropped) -> dict:
    """Recap counts for one run, from the cache and the attempt log."""
    cache_dir = Path(cfg["cache_dir"])
    keys = {cache_key(u, model) for u in units}
    outcomes, usage = Counter(), Counter()
    attempts_per_dialogue = Counter()
    for u in units:
        e = read_cache(cache_key(u, model), cache_dir)
        if e is None:
            continue
        attempts_per_dialogue[len(e.get("attempts", []))] += 1
        for a in e.get("attempts", []):
            outcomes[a["outcome"]] += 1
            for k, v in (a.get("usage") or {}).items():
                if isinstance(v, (int, float)):
                    usage[k] += v
                elif isinstance(v, dict):
                    for k2, v2 in v.items():
                        if isinstance(v2, (int, float)):
                            usage[f"{k}.{k2}"] += v2
    rejections = {k: v for k, v in sorted(outcomes.items()) if k.startswith("http_")}
    recap = {"attempts_total": sum(outcomes.values()),
             "answers_ok": outcomes.get("ok", 0),
             # the API refused the answer (HTTP 4xx other than 429), e.g. Groq's
             # json_validate_failed on an out-of-set label
             "rejections": sum(rejections.values()),
             "rejections_by_status": rejections,
             # finish_reason "length": the answer hit max_tokens (thinking counts)
             "cut_off_answers": outcomes.get("truncated", 0),
             "empty_answers": outcomes.get("empty", 0),
             "unparseable_answers": outcomes.get("unparseable", 0),
             "out_of_set_answers": outcomes.get("out_of_set", 0),
             "malformed_responses": outcomes.get("malformed_response", 0),
             "dialogues_needing_retry": sum(v for k, v in attempts_per_dialogue.items() if k > 1)}
    prompt_tok, total_tok = usage.get("prompt_tokens", 0), usage.get("total_tokens", 0)
    output_tok = total_tok - prompt_tok                 # completion + thinking / reasoning
    hidden_tok = (total_tok - prompt_tok - usage.get("completion_tokens", 0)
                  + usage.get("completion_tokens_details.reasoning_tokens", 0))
    price = cfg.get("price")
    cost = None if not price else round(prompt_tok * price["input"] / 1e6
                                        + output_tok * price["output"] / 1e6, 4)
    transport = 0
    if attempts_log(cfg).exists():
        for line in attempts_log(cfg).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                transport += rec.get("key") in keys and rec.get("outcome") == "transport"
    return {"model": model, "reasoning_setting": cfg["reasoning_setting"],
            "endpoint": cfg["endpoint"], "prompt_version": PROMPT_VERSION,
            "split": split, "limit": limit, "dialogues": len(units),
            "pairs": sum(len(u.pairs) for u in units),
            "cache_hits": hits, "new_requests": misses, "deferred": deferred,
            "failed_dialogues": failed_dialogues,
            "failed_dialogue_pairs": sum(len(u.pairs) for u in units
                                         if u.dialogue_id in set(failed_dialogues)),
            "max_attempts": cfg["max_attempts"],
            "attempt_outcomes": dict(sorted(outcomes.items())),
            "attempts_per_dialogue": {str(k): v for k, v in sorted(attempts_per_dialogue.items())},
            "transport_errors_logged": transport,
            "unlabelled_pairs_in_ok_dialogues": unlabelled_pairs,
            "multilabel_dropped": multilabel_dropped, "rows": len(rows),
            "recap_counts": recap,
            "usage_totals_over_all_attempts": dict(sorted(usage.items())),
            "tokens": {"prompt": prompt_tok, "output_billed": output_tok,
                       "thinking_or_reasoning": hidden_tok},
            "cost_estimate_usd": cost, "price": price,
            "labeller_git": _git_head(), "written_utc": _utc()}


def _report(rows, out_path, hits, misses, failed, multilabel_dropped=0):
    print(f"\n{'='*62}\nLABELLING COMPLETE -> {out_path}")
    print(f"{'='*62}")
    print(f"pairs labelled : {len(rows)}")
    print(f"cache hits     : {hits}   new requests: {misses}   failed dialogues: {failed}")
    print(f"multi-label dropped: {multilabel_dropped} (V2 policy: dropped, not collapsed to first)")
    if not rows:
        return

    agree = sum(1 for r in rows if r["teacher_correct"])
    print(f"teacher vs gold: {agree}/{len(rows)} = {100*agree/len(rows):.1f}% "
          f"(this is the student's accuracy ceiling)")

    counts = Counter(r["relation"] for r in rows)
    print(f"\nteacher label distribution ({len(counts)}/{len(DIALOGRE_RELATIONS)} types used):")
    for rel, c in counts.most_common():
        print(f"  {c:5d}  {rel}")

    missing = [r for r in DIALOGRE_RELATIONS if r not in counts]
    if missing:
        print(f"\nabsent from teacher output ({len(missing)}): {missing}")
    thin = [r for r, c in counts.items() if c < 20]
    if thin:
        print(f"\nfewer than 20 examples ({len(thin)}) - Phase 3 must merge or drop: {thin}")


# FINAL_PACKET_SPEC §1.4 and Gate 1 decisions: each new teacher relabels only
# after its own predictions are committed. Part A (lines 18 to 20) covers
# gemini-3.8-flash, the primary extra teacher. gpt-oss is secondary and needs
# its own part A2. The colon keeps "part A2" from matching part A.
PART_A_HEADING = "## Final packet, part A:"
PART_A2_HEADING = "## Final packet, part A2: gpt-oss"


def relabel_allowed(model: str) -> Tuple[bool, str]:
    """Is the PREREG section that gates `model` committed, with no blanks?"""
    which = teacher_config(model).get("prereg")
    if which is None:
        return False, f"{model} has no PREREG section and may not relabel"
    try:
        text = subprocess.run(["git", "show", "HEAD:PREREG.md"], cwd=REPO,
                              capture_output=True, text=True, check=True).stdout
    except Exception:
        return False, "PREREG.md is not committed"
    return part_a_ready(text) if which == "A" else part_a2_ready(text)


def prereg_section(text: str, heading: str) -> Optional[List[str]]:
    """Lines from `heading` up to the next '## ' heading, or None."""
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith(heading)), None)
    if start is None:
        return None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return lines[start:end]


def part_a_ready(text: str) -> Tuple[bool, str]:
    """Part A: the Flash lines 18, 19 and 20, no blanks."""
    sec = prereg_section(text, PART_A_HEADING)
    if sec is None:
        return False, f"PREREG.md at HEAD has no '{PART_A_HEADING}' section"
    if "____" in "\n".join(sec) or "YYYY-MM-DD" in "\n".join(sec):
        return False, "PREREG part A at HEAD still has blanks"
    for n in (18, 19, 20):
        if not any(l.lstrip().startswith(f"{n}.") for l in sec):
            return False, f"PREREG part A at HEAD has no line {n}"
    return True, ""


def part_a2_ready(text: str) -> Tuple[bool, str]:
    """Part A2 (gpt-oss): the heading, at least one numbered prediction, no blanks."""
    sec = prereg_section(text, PART_A2_HEADING)
    if sec is None:
        return False, f"PREREG.md at HEAD has no '{PART_A2_HEADING}' section"
    if "____" in "\n".join(sec) or "YYYY-MM-DD" in "\n".join(sec):
        return False, "PREREG part A2 at HEAD still has blanks"
    if not any(re.match(r"\s*\d+[a-z]?\.\s", l) for l in sec[1:]):
        return False, "PREREG part A2 at HEAD has no numbered prediction"
    return True, ""


def main():
    ap = argparse.ArgumentParser(description="Teacher-label DialogRE")
    ap.add_argument("--split", default="train", choices=["train", "dev", "test"])
    ap.add_argument("--limit", type=int, default=None, help="max dialogues")
    ap.add_argument("--model", default="", help=f"one of {sorted(TEACHERS)}")
    ap.add_argument("--sleep", type=float, default=1.0,
                    help="seconds between requests (0 for paid tier)")
    ap.add_argument("--dry-run", action="store_true",
                    help="report cache state and exit without calling the API")
    args = ap.parse_args()
    model = args.model or os.getenv("LLM_MODEL") or DEFAULT_MODEL
    if not teacher_config(model)["frozen"] and not args.dry_run:
        ok, why = relabel_allowed(model)
        if not ok:
            sys.exit(f"refusing to relabel with {model}: {why}")
    label_corpus(args.split, args.limit, model, args.sleep, args.dry_run)


if __name__ == "__main__":
    main()
