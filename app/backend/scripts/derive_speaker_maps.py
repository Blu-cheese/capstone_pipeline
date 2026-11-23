"""
Save the speaker-label -> name map for each frozen meeting, ONCE, derived from
the saved triples' window_text (no LLM call; Gate 1 kickoff instruction).

    python -m app.backend.scripts.derive_speaker_maps

Refuses to overwrite an existing results/track_a/speaker_maps.json.
"""
import json
import sys
from datetime import datetime, timezone

from .. import config, meetings


def main():
    if config.SPEAKER_MAPS.exists():
        sys.exit(f"{config.SPEAKER_MAPS} exists; it is derived once and not overwritten.")
    rosters = json.loads(config.ROSTERS.read_text(encoding="utf-8"))
    maps = {}
    for m in config.FROZEN_MEETINGS:
        smap = meetings.derive_speaker_map(m)
        off = set(smap.values()) - set(rosters.get(m, []))
        if off:
            sys.exit(f"{m}: derived names not on the roster: {off}")
        maps[m] = smap
        print(f"{m}: {smap}")
    out = {
        "_note": ("Diarization label -> attendee name, per frozen meeting. Derived from "
                  "output/triples_meeting_00N.json window_text lines matched to the .srt "
                  "by (start time, text). No LLM call. Every name is on data/rosters.json "
                  "and no label maps to two names. Keys use the parser's normalised form."),
        "derived_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "maps": maps,
    }
    config.SPEAKER_MAPS.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {config.SPEAKER_MAPS.relative_to(config.REPO)}")


if __name__ == "__main__":
    main()
