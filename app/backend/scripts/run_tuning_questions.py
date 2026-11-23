"""
Run the 4 tuning questions (results/track_a/tuning_questions.json) through
POST /ask once and save the responses, for the retrieval mode split in the
report numbers (spec §4.4). Tuning questions only; never the held-out set.

    python -m app.backend.scripts.run_tuning_questions
"""
import json

from fastapi.testclient import TestClient

from .. import config
from ..main import app


def main():
    qs = json.loads((config.RESULTS / "tuning_questions.json").read_text(encoding="utf-8"))["questions"]
    c = TestClient(app)
    runs = []
    for q in qs:
        r = c.post("/ask", json={"question": q["question"]}).json()
        runs.append({"id": q["id"], "response": r})
        modes = [(m["meeting_id"][-3:], m["mode"], m["status"]) for m in r["answer"]["meetings"]]
        print(f"{q['id']} mode={r['mode']} lines={r['answer']['lines_returned']} per meeting={modes}")
    out = config.RESULTS / "tuning_ask_runs.json"
    out.write_text(json.dumps({"runs": runs}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(config.REPO)}")


if __name__ == "__main__":
    main()
