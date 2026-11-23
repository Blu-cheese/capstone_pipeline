"""
Draw the fixed 30-triple labelling sample (spec §2.6), once.

    python -m app.backend.scripts.draw_label_sample

Commit results/track_a/label_sample.json before anyone labels; POST /labels
refuses until it is committed.
"""
from .. import config, labels


def main():
    s = labels.create_sample()
    print(("drew" if s["created"] else "already exists, reproduces from seed")
          + f" {config.LABEL_SAMPLE.relative_to(config.REPO)}: seed={s['seed']} allocation={s['allocation']}")
    for t in s["triples"]:
        print(f"  {t['triple_id']}  {t['subject']} -[{t['relation']}]-> {t['object']}")


if __name__ == "__main__":
    main()
