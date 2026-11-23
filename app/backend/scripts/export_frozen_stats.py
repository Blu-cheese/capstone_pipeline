"""
Export the frozen Track A graph statistics from the live Neo4j graph.

    python -m app.backend.scripts.export_frozen_stats            # writes graph_stats_frozen.json
    python -m app.backend.scripts.export_frozen_stats --check    # compares, writes nothing

Writing is refused when the file already exists (it is frozen). --check is the
spec §2.3 assertion: it exits 1 if the live graph differs.
"""
import argparse
import json
import sys

from .. import config, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare against the frozen file, write nothing")
    ap.add_argument("--force", action="store_true", help="overwrite an existing frozen file")
    args = ap.parse_args()

    if args.check:
        live = stats.compute_stats()
        diffs = stats.compare_to_frozen(live, stats.load_frozen())
        o = live["overall"]
        print(f"live: entities={o['entities']} relations={o['relations']} "
              f"discussed={o['discussed']}/{o['relations']} ({100 * o['discussed_share']:.2f}%) "
              f"checks={o['structural_checks']['passed']}/8 "
              f"by_meeting={[v['relations'] for v in live['by_meeting'].values()]}")
        if diffs:
            print("FROZEN STATS MISMATCH:\n  " + "\n  ".join(diffs))
            sys.exit(1)
        print("frozen stats hold: live graph matches graph_stats_frozen.json "
              "(Chunk / MENTIONED_IN excluded)")
        return

    if config.FROZEN_STATS.exists() and not args.force:
        sys.exit(f"{config.FROZEN_STATS} exists and is frozen. Use --check, or --force to overwrite.")
    out = stats.compute_stats()
    config.FROZEN_STATS.parent.mkdir(parents=True, exist_ok=True)
    config.FROZEN_STATS.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    o = out["overall"]
    print(f"wrote {config.FROZEN_STATS.relative_to(config.REPO)}: entities={o['entities']} "
          f"relations={o['relations']} discussed={o['discussed']}/{o['relations']} "
          f"({100 * o['discussed_share']:.2f}%) checks={o['structural_checks']['passed']}/8")


if __name__ == "__main__":
    main()
