"""Map each diarized voice to a script character by matching utterance text.

Run 2, step 2 of docs/TRACK_A_UI_FINAL.md. No LLM is involved: the diarized
transcript (test_data/processed/meeting_00N.srt, parsed with the pipeline's own
parser so the voice labels are the ones the job's Confirm speakers step uses)
is aligned word by word with the script in test_scripts/, and every voice gets
the character whose lines its words match most.

    app/backend/venv/bin/python -m app.backend.scripts.align_speakers_to_script meeting_003 meeting_005

Writes results/track_a/reprocess/<meeting>_speakers.json with the mapping and
the evidence: every utterance of every voice, the script turn it matched, and
how many of its words matched.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from preprocessing.transcript_parser import parse_transcript  # noqa: E402

SCRIPTS = {
    "meeting_001": "script_01_department_meeting.txt",
    "meeting_002": "script_02_department_followup.txt",
    "meeting_003": "script_03_board_of_studies.txt",
    "meeting_004": "script_04_department_procurement.txt",
    "meeting_005": "script_05_board_of_studies_followup.txt",
    "meeting_006": "script_06_lab_and_mou_followup.txt",   # demo upload (run 2, step 7)
}
TRANSCRIPTS = REPO / "test_data" / "processed"
OUT = REPO / "results" / "track_a" / "reprocess"
TURN = re.compile(r"^([A-Z][A-Z .'-]+):\s*(.*)$")
WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    return WORD.findall(text.lower().replace("'", ""))


def script_turns(path: Path) -> list[tuple[str, str]]:
    """[(Character, text)] from a test_scripts/ file: everything after the '---' line,
    one turn per 'NAME: text' paragraph, continuation lines joined."""
    lines = path.read_text(encoding="utf-8").splitlines()
    body = lines[next(i for i, l in enumerate(lines) if l.strip() == "---") + 1:]
    turns: list[list[str]] = []
    for line in body:
        m = TURN.match(line.strip())
        if m:
            turns.append([m.group(1).strip().title(), m.group(2).strip()])
        elif line.strip() and turns:
            turns[-1][1] += " " + line.strip()
    return [(c, t) for c, t in turns]


def align(meeting_id: str, transcript_path: Path = None) -> dict:
    script_path = REPO / "test_scripts" / SCRIPTS[meeting_id]
    srt_path = transcript_path or TRANSCRIPTS / f"{meeting_id}.srt"
    with contextlib.redirect_stdout(io.StringIO()):     # parsed as the upload job parses it
        transcript = parse_transcript(str(srt_path), meeting_id, prefer_srt=False)
    utts = transcript.utterances
    turns = script_turns(script_path)

    s_words, s_owner = [], []            # script words, (turn index) per word
    for ti, (_, text) in enumerate(turns):
        for w in words(text):
            s_words.append(w)
            s_owner.append(ti)
    u_words, u_owner = [], []            # transcript words, (utterance index) per word
    for ui, u in enumerate(utts):
        for w in words(u.text):
            u_words.append(w)
            u_owner.append(ui)

    matched: list[Counter] = [Counter() for _ in utts]   # per utterance: script turn -> matched words
    sm = SequenceMatcher(None, u_words, s_words, autojunk=False)
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            matched[u_owner[a + k]][s_owner[b + k]] += 1

    per_voice: dict[str, list[dict]] = {}
    for ui, u in enumerate(utts):
        n_words = len(words(u.text))
        if matched[ui]:
            ti, n = matched[ui].most_common(1)[0]
            char, text = turns[ti]
        else:
            ti, n, char, text = None, 0, None, None
        per_voice.setdefault(u.speaker_id, []).append({
            "start": round(u.start_time, 2), "text": u.text,
            "script_character": char, "script_turn": ti,
            "script_text": text, "matched_words": n, "words": n_words,
        })

    frozen = json.loads((REPO / "results" / "track_a" / "speaker_maps.json").read_text())["maps"].get(meeting_id, {})
    roster = json.loads((REPO / "data" / "rosters.json").read_text()).get(meeting_id) \
        or sorted({c for c, _ in turns})                 # meeting_006 has no roster: its script's cast
    voices, mapping = {}, {}
    for lab in sorted(per_voice):
        rows = per_voice[lab]
        by_char = Counter(r["script_character"] for r in rows if r["script_character"])
        by_words = Counter()
        for r in rows:
            if r["script_character"]:
                by_words[r["script_character"]] += r["matched_words"]
        top, top_n = by_char.most_common(1)[0]
        mapping[lab] = top
        voices[lab] = {
            "character": top,
            "utterances": len(rows),
            "utterances_matching_character": top_n,
            "utterances_by_character": dict(by_char.most_common()),
            "matched_words_by_character": dict(by_words.most_common()),
            "unmatched_utterances": sum(1 for r in rows if not r["script_character"]),
            "frozen_pipeline_name": frozen.get(lab),
            "other_character_lines": [r for r in rows if r["script_character"] not in (None, top)],
            "lines": rows,
        }

    chars = list(mapping.values())
    checks = {
        "every_voice_mapped": all(mapping.values()),
        "no_character_twice": len(chars) == len(set(chars)),
        "all_on_roster": all(c in roster for c in chars),
        "every_script_character_has_a_voice": sorted({c for c, _ in turns}) == sorted(set(chars)),
        "transcript_words_matched": round(sum(sum(c.values()) for c in matched) / max(1, len(u_words)), 4),
    }
    return {
        "meeting_id": meeting_id,
        "method": ("word-level alignment (difflib.SequenceMatcher, autojunk off) of the parsed diarized transcript "
                   "against the script; each utterance takes the script turn holding most of its matched words; "
                   "each voice takes the character most of its utterances match. No LLM."),
        "transcript": str(srt_path.relative_to(REPO)),
        "script": str(script_path.relative_to(REPO)),
        "script_characters": sorted({c for c, _ in turns}),
        "roster": roster,
        "derived_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mapping": mapping,
        "frozen_pipeline_mapping": frozen,
        "changed_from_frozen": {lab: [frozen.get(lab), name] for lab, name in mapping.items() if frozen.get(lab) != name},
        "checks": checks,
        "voices": voices,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("meetings", nargs="+", choices=sorted(SCRIPTS))
    ap.add_argument("--transcript", type=Path, help="transcript to align (one meeting only); default "
                    "test_data/processed/<meeting>.srt")
    ap.add_argument("--out", type=Path, help="output file (one meeting only)")
    args = ap.parse_args()
    if (args.transcript or args.out) and len(args.meetings) != 1:
        ap.error("--transcript and --out take one meeting")
    OUT.mkdir(parents=True, exist_ok=True)
    ok = True
    for m in args.meetings:
        res = align(m, args.transcript.resolve() if args.transcript else None)
        path = args.out.resolve() if args.out else OUT / f"{m}_speakers.json"
        path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        c = res["checks"]
        print(f"{m}: {res['mapping']}  -> {path}")
        print(f"  checks: {c}")
        for lab, v in res["voices"].items():
            print(f"  {lab}: {v['character']:<10} {v['utterances_matching_character']}/{v['utterances']} utterances, "
                  f"by character {v['utterances_by_character']}, unmatched {v['unmatched_utterances']}, "
                  f"frozen name {v['frozen_pipeline_name']}")
        ok &= all(v for k, v in c.items() if k != "transcript_words_matched")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
