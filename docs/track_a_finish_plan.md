# Track A: plan to finish

Written 2026-12-05 on branch `demo-fixes` (which is `track-a-ui` plus the two autorun commits), against `TRACK_A_UI_SPEC.md` §2.2, §3 and §4 and `docs/ui_status.md`.

This was read-only work. Nothing in the code, the graph, the label files or the meeting data changed. What ran:
- one batch of 7 read-only count queries against Neo4j (a READ transaction);
- `ffprobe` on the 5 meeting MP3s;
- `docker stats`, `docker info`, `top` and `memory_pressure`;
- a word-overlap comparison of the meeting_003 and meeting_005 transcripts with their scripts.

There were no LLM calls, no diarization run and no tests. Hour figures are my estimates of focused work, plus or minus about 30%.

## Verdicts

1. **The upload and jobs path is the whole remaining gap.** Doing §2.2 properly, plus the UI and Gate 3, is about **37 h**. The spec's own fallback ("process from the CLI and view in the UI") is about **17 h**. Section 1 has the item list and the cheaper paths.
2. **The live demo can't upload audio.** Diarization ran at 2.1 to 2.8 times the audio length on Aug 30, so even a 2-minute meeting takes 4 to 6 minutes. The demo's "upload a short meeting" step has to be a pre-diarized transcript.
3. **Today, a sixth meeting breaks the frozen-stats check in about 10 places.** The smallest fix:
   - filter the stats queries to the 5 frozen meetings;
   - scope `report_graph.py` the same way;
   - keep new runs out of `output/`.

   That's about 1.5 h. I checked that the scoped queries give 362 / 469 today.
4. **The name swap is not a diarization error.** Every diarization label in meetings 003 and 005 matches one script character.
   - The chair, Keshavan, is never addressed by name in either meeting.
   - In each meeting, Flash-Lite put an on-roster name on the wrong label.
   - The roster check can't catch a wrong name that is on the roster.
   - "Elimination" then turned one error plus one gap into a two-person swap.
5. **A new 6 to 8 minute meeting takes about 25 to 35 minutes of machine time,** mostly diarization, plus writing the script.
6. **Memory: no, not with Opera and VS Code open.** They use about 5.5 GB on their own right now, and 4.3 GB of swap is already in use. With them closed and the Docker VM capped at 2 GB it is borderline (about 7.6 to 8.6 GB). Diarization's peak has never been measured.

---

## 1. What's missing

### Before any new meeting goes in (whichever path)

| ID | Item | Size | Depends on |
|---|---|---|---|
| P1 | **Held-out QA, if it will be run at all:** run it before a sixth meeting is ingested. A sixth meeting changes `/ask`'s default scope (`ask.py:237`) and could change the GPU answer. | 0.5 h machine (60 `/ask` calls), plus Adithya's scoring | Adithya's call on authorship (every commit of `heldout_questions.json` has a Claude trailer) |
| P2 | GPU hand check in `docs/gpu_check.md` (the Gate 2 requirement, still open) | 0.5 h, Adithya | none |
| P3 | **Fresh Neo4j dump of the current DB.** The Nov 23 dump predates the 59 chunks, the vector index and `MENTIONED_IN`. Stop with `docker stop -t 60 capstone-neo4j`, dump, start, run `--check` | 0.5 h | none |
| P4 | **Measure diarization once.** Copy `meeting_001.mp3` into a scratch folder and run `diarize.py` there under `/usr/bin/time -l` for max RSS and wall time. Never run it in place, because it writes `.srt` / `.txt` next to the audio. | 0.5 h attended, about 10 to 15 min machine | Opera and VS Code closed, nothing else heavy |
| P5 | Docker Desktop VM from 4 GB to 2 GB (Gate 1 proposal; not done, `docker info` still says 4 GB) | 0.25 h, Adithya | Stop Neo4j with `-t 60` first |

### Backend (§2.2)

| ID | Item | Size | Depends on |
|---|---|---|---|
| B1 | **Scope the frozen-stats check to the 5 meetings** (section 3), with a test | 1.5 h | none. Must land before any sixth-meeting write |
| B2 | **Meeting registry.** 12 of the 16 `FROZEN_MEETINGS` uses outside `config.py` need to cover new meetings: `ask.py:237`, `main.py:42`, `meetings.py:177/182/189`, `read_api.py:36/62/88/149/190/223`. The remaining uses stay frozen: `labels.py:69/73`, `derive_speaker_maps.py`, `backfill_chunks.py`, `meetings.py:197`. `meetings.py` also reads fixed paths (`test_data/processed/`, `output/`, `speaker_maps.json`), so new meetings need their own folder, e.g. `results/track_a/meetings/<id>/{transcript.srt, triples.json, speaker_map.json, aliases.json, job.json}` | 4 h | B1; decision D3 (`/ask` default scope) |
| B3 | **`run_meeting()` wrapper.** Gate 1 proposed it and it was **never built**. It should do what `pipeline.main()` does per meeting (speaker naming, `process_meeting`, save triples) with an `on_progress` callback. `extract_meeting` has no progress hook (the loop is at `extractors/llm_extractor.py:419`). The CLI's output must stay byte-identical; check that with the mock extractor, as was done for `query.py` at Gate 2 | 3 h | none |
| B4 | **Diarization subprocess wrapper.** It runs `/opt/homebrew/Caskroom/miniconda/base/envs/whisper-diarization/bin/python …/whisper-diarization/diarize.py -a <copy> --device cpu --no-stem --whisper-model medium.en --batch-size 8`, with the job folder as cwd (`diarize.py` makes `temp_outputs_<pid>` in cwd). It needs a timeout, and it should warn when it finds fewer speakers than the roster. There's no "i of n" counter, only elapsed time | 2 h | P4 |
| B5 | **Job runner.** One worker and one job at a time. State goes to a JSON file on disk. Stages: diarize / parse / extract / resolve / write, each with status, counter, elapsed time and warning. A failed stage stops the job and keeps its error, and nothing is written before every earlier stage passes. `insert_triples` commits one triple at a time (one auto-commit `session.run` per triple, `graph/neo4j_graph.py:157`), so a failure mid-write needs a cleanup that deletes edges with `source_meeting = <id>` and nodes with `first_meeting = <id>` | 4 h | B3, B4 |
| B6 | **Write-stage extras:** <ul><li>Seed the resolver with existing entity names. The Aug 31 CLI run resolved all 5 meetings in one process; a lone sixth meeting would otherwise only merge on exact names.</li><li>Save `resolver.aliases`, so "Merged aliases" works for new meetings.</li><li>Write chunks, embeddings, `r.chunk_ids` and `MENTIONED_IN` by generalising `scripts/backfill_chunks.py`.</li><li>Save the speaker map.</li></ul> | 3 h | B3 |
| B7 | **Endpoints.** `POST /meetings` (multipart: file, meeting id, model, plus date and attendees if D2 says yes). It rejects frozen or existing ids and returns 409 while a job runs. Also `GET /jobs/{id}` and `GET /jobs/current`. `python-multipart` **is not installed** in `app/backend/venv`, and FastAPI needs it for `File`/`Form`, so add it to `requirements.txt` and the lock file | 2 h | B5 |
| B8 | **Tests:** <ul><li>a job with a fake diarizer and the mock extractor;</li><li>a `ParseError` stops before write;</li><li>busy returns 409;</li><li>a fake sixth meeting leaves the frozen check green.</li></ul>Write tests need a **throwaway Neo4j restored from the dump** (as at Gate 1), never the real DB. | 4 h | B1 to B7, P3 |

### Frontend (§3)

| ID | Item | Size | Depends on |
|---|---|---|---|
| F1 | **Meetings screen.** The dropzone, meeting name, model picker and Process button exist but are disabled (`MeetingsPage.tsx:46-64`). Steps: <ol><li>Enable them for audio or a transcript.</li><li>POST the upload.</li><li>Poll `GET /jobs/{id}` every 2 s.</li><li>Drive the existing tracker markup from the job: counter, elapsed time, and the warning slot showing the real `ParseError`.</li><li>Show a failed-stage state.</li><li>Refresh the table when the job finishes.</li></ol>Optional: split the summary row into "frozen 362 / 469" and "total". | 4 h | B7 |
| F2 | Check Meeting view, Graph and Ask with a sixth meeting: filters list it, aliases show, Ask scope | 1 h | B2 and one ingested meeting |
| F3 | (Optional) Recheck the empty-graph state live, against an empty throwaway Neo4j. `ui_status.md` notes it wasn't rechecked | 0.5 h | none |

### Gate 3 (§4)

| ID | Item | Size | Depends on |
|---|---|---|---|
| G1 | **Fresh-meeting test (§4.2):** <ol><li>Write a script.</li><li>TTS.</li><li>Upload through the UI.</li><li>Record the stage timings.</li><li>Check the speaker map against the script (section 4).</li><li>Run `export_frozen_stats --check` afterwards.</li></ol> | 3 h attended, plus 1 to 2 h to write the script | everything above, P1, P3 |
| G2 | `docs/DEMO.md`: bring back "upload a short meeting" as a **transcript** upload (section 5 explains why not audio). Update the 362 / 469 wording if the summary row changes | 0.5 h | F1, G1 |
| G3 | Screenshots of the add form and a running tracker | 0.5 h | F1 |
| G4 | **Report numbers and recap.** Regenerate `results/track_a/REPORT_NUMBERS.md` (its labels section still says "No labels yet"), update `RECAP_TRACK_A_UI.md`'s Numbers table, and add the stage timings. With the `.env` override set, the script reads `demo_labels.jsonl`; that file is identical to the real one today, but unset the override first to be safe | 1 h | labels part: none. Timings: G1 |
| G5 | CLAUDE.md §6b and `docs/ui_status.md` | 0.5 h | end |
| G6 | **Gate 3 STOP:** Adithya runs DEMO.md on a clean start | 0.5 h | last |

### Totals and paths

| Path | What | Size |
|---|---|---|
| **A. Full §2.2** | P1 to P5, B1 to B8, F1 to F2, G1 to G6 | **about 37 h** |
| B. Transcript-only upload | As A without B4. Diarize from the command line first. This also removes the memory risk from the app | about 34 h |
| **C. Spec's own cut** ("process from the CLI, view in the UI") | P1 to P5, B1, B2, B6 as a command-line ingest script that calls `resolve_speakers` and `process_meeting` the way `main()` does, G1 from the command line, G4 to G6 | **about 17 h** |
| D. Stop here | Report the upload path as not built (it is on the spec's cut list); P2, G4 to G6 only | about 2.5 h |

**Recommendation: C, unless the panel must see a live upload.** C still gets a sixth meeting into the graph, the report and the app. It also shows that the frozen numbers survive it, which is the continual-accumulation claim. A adds about 20 h for a demo moment that has to use a transcript anyway.

---

## 2. The upload path today

**Doesn't exist:**

- **`POST /meetings`:** `main.py` has only `GET /meetings` and `GET /meetings/{id}` (lines 59 to 72).
- **`GET /jobs/{id}`:** no route, no job model, no worker.
- **`python-multipart`:** not in `app/backend/venv`, so an upload route couldn't even be declared.
- **The `run_meeting` wrapper and the extractor progress hook:** Gate 1 proposed both, and Gate 2 lists both under "Not built".

**Exists:**

- **The tracker:** `read_api.pipeline_summary()` (lines 55 to 82) builds a *static* 5-stage card for the Aug 31 run of the frozen meetings, from:
  - `output/coverage.json`;
  - `output/adherence_constrained.json`;
  - the parse checks on the 5 transcripts;
  - live Neo4j counts.

  The frontend renders it through `GET /meetings`, with the warning slot wired to the frozen transcripts' `ParseError` results.
- **The upload UI:** the dropzone, meeting name, model picker (one option) and Process button are rendered but disabled ("Upload is not enabled in this build").
- **`db.write()`:** exists, and its docstring already names "the (optional) upload path" as an intended user.

**What the pipeline offers as a library** (the Gate 1 table, still true):

| Stage | Callable in memory? | Note |
|---|---|---|
| diarize | **No** | `diarize.py` runs at module level in its own conda env. Subprocess only |
| parse | yes, `parse_transcript(path)` | Raises `ParseError` with `to_dict()` for the warning slot (built at Gate 2) |
| speaker naming | yes, `resolve_speakers(transcript, model, roster)` | One LLM call. **Called from `pipeline.main()`, not `process_meeting()`** |
| window | yes, `chunk_transcript(t, 15, 5)` | |
| extract | yes, `LLMExtractor.extract_meeting(windows, meeting_date)` | No progress callback |
| resolve | yes, `EntityResolver(roster_names).resolve_triples()` | Aliases only in memory; not seeded from the graph |
| write | yes, `KnowledgeGraph.insert_triples()` | One autocommit per triple; MERGE on entity name; CREATE per edge |

Gate 2 did build some reusable pieces, all on the query and read side:
- `query.run_query()` / `AskResult`;
- the chunk and embedding code (`embeddings.py`, `backfill_chunks.py`), written for the frozen 5;
- the `ParseError` checks.

---

## 3. Frozen stats

### How the assertion works now

`python -m app.backend.scripts.export_frozen_stats --check` calls `stats.compute_stats()`, then `compare_to_frozen()` against `results/track_a/graph_stats_frozen.json`.

**What `compute_stats()` reads:**
- the 16 queries in `stats.QUERIES` (`app/backend/stats.py:28-45`), all over the **whole graph**;
- `output/adherence_constrained.json` and `output/coverage.json` (`stats.py:83-84`);
- the 8 structural checks, which come from running `benchmarks/report_graph.py`. Its `load_neo4j()` reads **every** `RELATION` edge (lines 55 to 66), and its roster check uses **every** roster in `data/rosters.json` (lines 144 to 151).

**What the comparison covers:** `comparable()` (lines 133 to 143) compares `overall`, `by_meeting`, the non-app labels and relationship types, and `graph_written_at`. It ignores `exported_at`, the query text, `:Chunk` and `MENTIONED_IN`.

### What a sixth meeting would change today

| Field | Why it changes |
|---|---|
| `overall.entities`, `entity_types` | new `:Entity` nodes |
| `overall.relations`, `relation_types`, `discussed`, both `discussed_share` fields | new edges |
| `overall.meetings`, and `by_meeting` gaining a `meeting_006` key | `rel_by_meeting` is unscoped |
| `entities_in_more_than_one_meeting`, `entities_by_meeting_span` | frozen entities such as Jayashree gain a sixth meeting |
| `speaker_placeholder_entities`, `isolated_entities` | whole-graph counts (a change is unlikely, but they aren't scoped) |
| `graph_written_at` | `max(r.ingested_at)` moves |
| `taxonomy_adherence_*`, `extraction_windows` | **a CLI run with the default `--output-dir ./output` overwrites both files** (`pipeline.py:353-369`) |
| `structural_checks` | whole-graph `report_graph.py`: <ul><li>a new attendee on `data/rosters.json` fails "every roster attendee exists";</li><li>any new name that sounds like a roster name fails "no unmerged ASR name variants".</li></ul> |

**Not affected:**
- `first_meeting`, `first_seen` and `type` are set `ON CREATE` only, so `by_meeting[frozen].entities_first_seen` and `entity_types` for frozen nodes don't move.
- The frozen meetings' own per-meeting counts don't move either.

### The smallest change (described, not made)

1. **`stats.py`:** pass `f=config.FROZEN_MEETINGS` to `db.read` (it already takes `**params`).
   - Add `WHERE r.source_meeting IN $f` to the 8 relation queries: `relations`, `rel_by_meeting`, `rel_type_overall`, `rel_type_by_meeting`, `entities_by_meeting`, `multi_meeting_entities`, `meeting_dates`, `ingested_at_range`.
   - Add `WHERE e.first_meeting IN $f` to the 5 entity queries: `entities`, `new_entities_by_meeting`, `entity_type`, `speaker_placeholders`, `isolated_entities`.
   - Leave `version`, `other_labels` and `other_rel_types` alone.
   - Don't regenerate the frozen JSON: query text isn't compared.
2. **`benchmarks/report_graph.py`:**
   - add `WHERE r.source_meeting IN $ms` to `load_neo4j()`, passing its existing `MEETINGS` list (line 30);
   - build the roster check from `rosters[m] for m in MEETINGS` only.

   That's 2 lines.
3. **New runs never write to `output/`:** the job writes to the meeting's own folder, and the command-line equivalent passes `--output-dir`. This is a rule, not code.
4. **A test:** stub `db.read` to add a fake meeting_006's rows, then assert the comparison still passes.

**Checked today, read-only:**

| Count | Live |
|---|---|
| All entities | 362 |
| Entities with `first_meeting` in the 5 | 362 |
| Entities with `first_meeting` null | 0 |
| Entities touching a frozen-meeting edge | 362 |
| Edges in the 5 meetings | 469 |
| Isolated entities | 0 |

So the scoped queries reproduce the frozen numbers exactly today, and stay fixed because nothing deletes edges and `first_meeting` is never updated.

**What the scoped check still can't see:**
- A sixth meeting overwrites `last_seen` / `last_meeting` on shared entities (`neo4j_graph.py:132-133`), and can add a second type label. Neither is a paper number.
- A destructive write, such as `--clear-graph`, would still be caught.

---

## 4. The name swap in meetings 003 and 005

### Where names get assigned

1. **Script:** `test_scripts/script_0N_*.txt` lines read `KESHAVAN: text`. `generate_audio.py` gives each character a voice (`VOICE_MAP`, lines 43 to 59). The names exist only in the script; the audio carries no labels.
2. **Diarization** (`whisper-diarization/diarize.py`, NeMo MSDD) clusters voices into anonymous `Speaker N` labels, numbered arbitrarily per meeting. That's why Jayashree is `SPEAKER_0` in 003 and `SPEAKER_1` in 005.
3. **Parser:** `Speaker N:` becomes `speaker_id = SPEAKER_N`.
4. **Naming:** `pipeline.main()` (lines 302 to 310) calls `resolve_speakers(transcript, roster=data/rosters.json[meeting])` in `preprocessing/speaker_naming.py`:
   - `infer_speaker_names` (lines 142 to 252) makes **one Flash-Lite call at temperature 0** with `ROSTER_SYSTEM_PROMPT` (lines 59 to 81) over `[SPEAKER_n] text` lines;
   - names not on the roster are dropped (lines 208 to 213);
   - a duplicated name is kept only on the label with more utterances (lines 216 to 236);
   - **elimination** (lines 238 to 250) fills in the last free label: if the label count equals the roster size and exactly one label and one name are left, they're paired;
   - `apply_speaker_names` (lines 255 to 265) rewrites `speaker_id` to the name, in place.
5. `chunk_transcript` renders `[Name] (t): text` into the extractor prompt, so the name ends up in triples as subject or object and becomes an `:Entity` node.
6. **Display:** the app's `results/track_a/speaker_maps.json` was derived at Gate 2 from the triples' `window_text`. It's a faithful copy of step 4's result.

**The raw naming response is not saved anywhere.** Only the console log survives, quoted in `results/PIPELINE_FIXES_AUG30.md` §2.3.

### What the data shows

**Diarization is clean.** Each utterance of at least 3 words was matched to its best script line by word overlap:

| Meeting | Label | Script character (votes) | Pipeline named it |
|---|---|---|---|
| 003 | SPEAKER_0 | JAYASHREE 46 | Jayashree |
| 003 | SPEAKER_1 | **KESHAVAN 33**, JAYASHREE 1 | **Kumar** |
| 003 | SPEAKER_2 | PRIYA 21 | Priya |
| 003 | SPEAKER_3 | **KUMAR 24**, PRIYA 1 | **Keshavan** |
| 005 | SPEAKER_0 | PRIYA 16 | Priya |
| 005 | SPEAKER_1 | **JAYASHREE 36** | **Keshavan** |
| 005 | SPEAKER_2 | **KESHAVAN 36** | **Jayashree** |
| 005 | SPEAKER_3 | KUMAR 21 | Kumar |

**The name "Keshavan" is never spoken in either meeting.**
- In 003 the chair is called "sir" twice.
- In 005 nobody addresses him at all.
- ASR spells Jayashree "Jaishree" or "Jai Sri".

So the model has no direct evidence for the chair's label.

### Why it happened

**meeting_003.**
- The model returned the *string* `"null"` for SPEAKER_1, the chair. A JSON null would have been skipped silently; the string was rejected with "not on the roster". That much was reasonable.
- But it gave "Keshavan" to SPEAKER_3, who is Kumar, with no evidence: the name never occurs.
- The transcript pointed the other way. At 101.6 s the chair says "Kumar, can you prepare a brief justification…", and the next turn is SPEAKER_3.
- SPEAKER_3 also interrupts with "Jaishree, hold on." (40.8 s), which reads like a chair.
- Elimination then gave the only free label (SPEAKER_1) the only free name, Kumar. Result: Keshavan and Kumar swapped.

**meeting_005.**
- The model named SPEAKER_2, the chair, "Jayashree". The chair is exactly the person who *says* "Jai Sri, Status." (143.9 s) and "Jaishree, present the signature at the April meeting" (195.8 s). That is the case the prompt's rule 3 forbids ("Someone who says 'Pavan, start with the lab' is not Pavan").
- It named SPEAKER_1, the real Jayashree, "Ramesh". She says "Ramesh has gone back to them" (182.1 s) and "Ramesh has prepared a note…" (437.2 s): the same error, a mentioned name given to the person mentioning it.
- Ramesh isn't on the 005 roster, so that was rejected.
- Elimination gave SPEAKER_1 the only free name, Keshavan. Result: Jayashree and Keshavan swapped.

**Common cause, in four parts:**
1. The chair is never named.
2. Flash-Lite sometimes attaches a name to the speaker who says it, despite rule 3.
3. The roster check only stops off-roster names.
4. Elimination is valid only if the other n − 1 assignments are right. Here it turned "one wrong name plus one unknown label" into "two wrong names".

Without elimination, each meeting would have had one mislabelled speaker plus one speaker whose triples were dropped (`drop_placeholder_triples`). That's lost facts instead of misattributed ones.

The Aug 30 log (`SPEAKER_1 -> Kumar` in 003 and `SPEAKER_1 -> Keshavan` in 005, both "by elimination") matches the speaker maps in the Aug 31 frozen graph. So the same mapping came out of a second run at temperature 0.

### What to do for new meetings (the frozen graph stays as is)

- **Script rule:** every attendee, including the chair, is addressed by name at least once, in a spelling ASR handles (the roster spelling).
- **Guard for synthetic meetings:** before the write stage, compare the naming map with the script using the word-overlap check above (about 20 lines), and stop the job if they disagree. For real meetings, show the map in the tracker for a person to confirm (optional UI).
- **Code options:** these change pipeline behaviour for new meetings only, so they need decision D6.
  - Drop elimination.
  - Add a vocative check: a label whose own line starts "X, …" can't be X. This catches the 005 error.
  - Add a reply check: the turn after "X, …" is probably X. This catches the 003 error.

---

## 5. New meetings

### How the existing five were made

**Scripts:**
- Written by hand: `test_scripts/script_01` to `script_05`, 578 to 1,055 words, 27 to 58 dialogue lines.
- Format: `NAME: text`, with a header block.
- `parse_script()` takes a line as dialogue when it matches `^[A-Z][A-Z0-9_]*\s*:`, so free-text headers such as "Speakers: 4" are ignored. An all-caps header like `NOTE:` would be **spoken** as a speaker.

**Two casts:**
- Scripts 1, 2 and 4: Jayashree, Ramesh, Meera, Pavan.
- Scripts 3 and 5: Keshavan, Jayashree, Kumar, Priya.

**Voices** (`generate_audio.py:43-59`), all Edge-TTS neural voices, one distinct base voice per character:

| Character | Voice |
|---|---|
| Jayashree | `en-IN-NeerjaNeural` |
| Meera | `en-AU-NatashaNeural` |
| Priya | `en-US-AriaNeural` |
| Chetana (no meeting uses her) | `en-GB-SoniaNeural` |
| Ramesh | `en-IN-PrabhatNeural` |
| Pavan | `en-US-GuyNeural` |
| Kumar | `en-GB-RyanNeural` |
| Keshavan | `en-US-ChristopherNeural` |

- **A new character name with no entry falls back to `en-US-AriaNeural`, Priya's voice.** Put the two in one meeting and diarization will merge them; that was the Aug 30 Neerja / Neerja-Expressive bug.
- Add a distinct voice for any new character, and keep each meeting to 4 speakers.

**Generation:**
- One Edge-TTS request per line, rate +0%, 0.4 s pacing, 5 retries with backoff.
- **It aborts the whole file** if any line fails.
- Lines are joined with 500 ms pauses into an MP3.
- It prints seconds per word: expect about 0.53 to 0.58; much lower means dropped lines.
- Edge-TTS is an online Microsoft service, so it needs the network.
- Environment: the base conda Python (`/opt/homebrew/Caskroom/miniconda/base/bin/python`: edge_tts 7.2.8 and pydub) plus `/opt/homebrew/bin/ffmpeg`.

### Steps for meeting_006

1. **Script:** write `test_scripts/script_06_<topic>.txt`.
   - Follow section 4's naming rule.
   - Use existing cast names, or add voices.
   - **Topic:** something that continues an existing thread *without* rupee amounts (for example the Infosys signature or the bridge module). That keeps the hand-checked GPU answer and the cafeteria trap unchanged, and still shows cross-meeting linkage (decision D5).
2. **Audio:** `/opt/homebrew/Caskroom/miniconda/base/bin/python test_scripts/generate_audio.py test_scripts/script_06_….txt <work dir>/meeting_006.mp3`. Check the seconds-per-word line.
3. **Diarize** in the work dir, never in `whisper-diarization/`, which holds the frozen MP3s and `.srt` files that would be overwritten:

   ```
   cd <work dir> && /opt/homebrew/Caskroom/miniconda/base/envs/whisper-diarization/bin/python \
     /Users/adithyashetty/Desktop/capstone_project/whisper-diarization/diarize.py \
     -a meeting_006.mp3 --device cpu --whisper-model medium.en --batch-size 8 --no-stem
   ```

   Keep `--device cpu`: `mps` breaks it. Check that it found 4 speakers.
4. **Check the speaker map against the script** (section 4) once naming has run.
5. **Ingest:** through the job (path A) or the ingest script (path C).

   **Don't ingest with plain `pipeline.py` before B1 and B2.** It would:
   - overwrite `output/coverage.json` and `output/adherence_constrained.json` with the default `--output-dir`, so the frozen check fails;
   - with the default `--neo4j-password password`, fail to connect and **silently fall back to a flat file** (`pipeline.py:163-167`), exiting 0;
   - write no chunks;
   - not seed the resolver;
   - leave meeting_006 invisible in the app.

   Never pass `--clear-graph`.
6. **After:**
   - `export_frozen_stats --check` must still pass;
   - run the backend tests;
   - open meeting_006 in the app.

### Time per meeting on this Mac

Measured from the Aug 30 file times, assuming the five diarizations ran back to back. meeting_001 has no start time.

| Meeting | Audio | Diarization | Ratio |
|---|---|---|---|
| 002 | 367 s | 1,022 s (17.0 min) | 2.8× |
| 003 | 512 s | 1,359 s (22.7 min) | 2.7× |
| 004 | 447 s | 959 s (16.0 min) | 2.1× |
| 005 | 481 s | 993 s (16.6 min) | 2.1× |

| Step | Time |
|---|---|
| Write the script (team) | 1 to 2 h |
| TTS | about 1.5 min (Aug 30: 79 to 101 s between consecutive MP3s) |
| Diarization | about 2.1 to 2.8 times the audio length: 16 to 23 min for a 6 to 8.5 minute meeting |
| Naming, extraction, resolve, write | under 1 min (Aug 31: all 5 meetings' edges were written within 3 minutes at `--request-delay 0.2`) |
| Chunks and embeddings | about 10 s (MiniLM load about 8 s) |
| Checks | 5 to 10 min |
| **Total machine and wall time** | **about 25 to 35 min for a 1,000-word script**; about 10 to 12 min for a 300-word one |

The diarization times are from one evening with unknown background load. CPU contention and swap would make them slower; P4 gives a current number.

---

## 6. Memory: can Neo4j, the backend, the frontend and a diarization job run together in 8 GB?

**No, not as the machine is used today. Borderline at best with everything else closed.**

| Component | Memory | Source |
|---|---|---|
| Docker VM (holds Neo4j) | **2.78 GB** host footprint now; VM ceiling 4.0 GB | `top` (`com.apple.Virtualization`), `docker info` |
| Neo4j inside it | 1.02 GiB (heap 512m, page cache 256M, plus off-heap and the vector index) | `docker stats`; only `capstone-neo4j` runs, the OTel stack is stopped |
| Backend (pid 29766) | 85 MB now, MiniLM not loaded; **0.52 GB** with MiniLM loaded | `top`; Gate 1 measurement |
| Vite dev server | about 0.2 to 0.3 GB, plus a browser tab of about 0.3 GB | Gate 1 estimate; not running now |
| Diarization | **never measured.** Estimated peak 3 to 3.5 GB | See below |
| macOS | about 1.5 to 2 GB | estimate |
| Other apps right now | Opera about 4.1 GB across helpers, VS Code about 1.5 GB, WhatsApp 0.35 GB | `top` |
| System state | swap 4.3 of 5.1 GB used; `memory_pressure` reports 33% free | |

**How the diarization estimate is built.** `diarize.py` loads one model at a time and deletes each before the next. In order, with the size on disk:

| Order | Model | Size |
|---|---|---|
| 1 | faster-whisper medium.en | 1.4 GB |
| 2 | MMS-300m forced aligner | 1.2 GB |
| 3 | NeMo MSDD | 0.2 GB |
| 4 | `kredor/punctuate-all` | 2.1 GB |

So the peak should be the punctuation model plus the torch and NeMo runtime: about 3 to 3.5 GB (Gate 1 said 2.5 to 4). CPU memory freed by torch isn't always returned to the OS, so it could be higher.

**Sums:**
- The four Track A pieces: about 2.8 + 0.5 + 0.6 + 3.0 to 3.5 = **6.9 to 7.4 GB**. Add macOS and it's 8.4 to 9.4 GB.
- With the Docker VM capped at 2 GB (P5), the VM's share falls to about 1.5 to 2 GB, so the total is about **7.6 to 8.6 GB**.
- With Opera and VS Code also open, it's 5 to 6 GB more.

macOS will compress and swap rather than crash, so a job would finish, but diarization (CPU-bound) and the app would both slow down.

**What to do:**
1. Measure once (P4).
2. Cap the Docker VM at 2 GB (P5).
3. Run diarization only with Opera closed, and never during the demo.
4. The demo uploads a pre-diarized transcript.
5. The job runner already allows one job at a time, and B4 could refuse to start diarization when free memory is low (optional).

---

## Decisions for Adithya

| # | Decision | My suggestion |
|---|---|---|
| D1 | Path A, B, C or D (section 1) | **C**, unless the panel must see a live upload |
| D2 | Add **date** and **attendees** fields to the upload form? The wireframe has only name, expected speakers (dropped at Gate 1) and model. Without attendees, naming runs open-ended with no roster, which was worse on Aug 30. Without a date, `stated_at` is null | Yes, both. Store them in the meeting's folder, not in `data/rosters.json` or `data/meeting_dates.json` |
| D3 | After a sixth meeting, should `/ask` default to all meetings or to the frozen 5? The held-out QA and the GPU check assume 5 | All meetings in the UI; the eval scripts pass the 5 explicitly |
| D4 | Held-out QA: run it before ingest (team-written set) or drop it | Your call (authorship); either way, before any ingest |
| D5 | Who writes script 06, and on what topic | The team; a continuing thread with no rupee amounts |
| D6 | Speaker-naming guard for new meetings: script check only, or a code change (drop elimination, vocative and reply checks) | Script check for the fresh-meeting test; code change only if real meetings are planned |
| D7 | Cap the Docker VM at 2 GB | Yes |
