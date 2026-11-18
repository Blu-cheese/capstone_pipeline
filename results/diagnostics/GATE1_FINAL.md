# Final packet Gate 1 report (FINAL_PACKET_SPEC §1.1 to §1.3)

November 18, 2026. Spec as amended at docs commit `d45fd3a`. Pipeline HEAD `865dcaf`, tree clean apart from the new `results/diagnostics/final_gate1/` (smoke outputs and the script that made them, `smoke_teachers.py`). No training runs, no code changes. All five suites pass at HEAD: test_fkd 59, test_conditions 106, test_harness 16, test_parsers 38, test_pipeline_fixes 87.

Frozen data untouched: the Flash-Lite cache has 800 files with digest `cc1acb45dbcdc2f9` before and after the smoke tests, and `data/labeled/dialogre_train.json` has the same mtime. Nothing in `PHASE6_7_SPEC.md` §0 or `RQ3_SPEC.md` §0 conflicts with the spec.

---

## Verdict: both new teachers hit a stop

1. **Gemini 2.5 Flash is unavailable to this account.** Every call returns 404: "This model models/gemini-2.5-flash is no longer available to new users. Please update your code to use models/gemini-3.8-flash". The model still appears in `/models`, but generation is blocked. Per Google's docs it is deprecated, shuts down on December 1, 2026, and "Access to the 2.5 models is limited to users who have actively used them in the past." No Flash smoke test was possible, so the thinking-tokens check couldn't be done.
2. **gpt-oss-20b meets the spec's stop rule.** `strict: true` is accepted, but it does not constrain the output. In 1 of 14 calls the model generated a relation outside the 37-label enum. Groq's server rejected it with HTTP 400 ("Error: jsonschema: '/labels/2/relation' does not validate with ... enum"). In another call, it returned an empty generation (400, `json_validate_failed`). The 12 successful responses are clean: 62 of 62 pairs labelled, 0 out-of-set labels. No invalid label can reach a cache, because Groq rejects the whole response. But the "constrained decoding" guarantee doesn't hold in practice, and the spec says stop.

### Decisions needed

| # | Decision | Options | My recommendation |
|---|---|---|---|
| 1 | Replacement for 2.5 Flash | a pinned newer Flash, e.g. `gemini-3.8-flash` (the model the API error names), `gemini-3.5-flash`; or drop to one new teacher | `gemini-3.8-flash`, pinned (not `gemini-flash-latest`), after its own 10-dialogue smoke test. **Thinking can't be off:** the docs say "Reasoning cannot be turned off for Gemini 2.5 Pro, Gemini 3, or Gemini 4 models", so it would run at the lowest setting (`reasoning_effort: "minimal"`). That reverses the "thinking off" decision and goes in the deviation list |
| 2 | gpt-oss | (A) the spec's Llama 3.1 8B fallback; (B) keep gpt-oss, retry any 400, and declare it a deviation | (B), if you accept that stored labels then come from "sample until the server accepts". In practice that is rejection sampling, not constrained decoding. It's cheap and quick. (A) gives real grammar-constrained decoding, but `LLAMA_AWS_PLAN.md` doesn't exist in either repo, so it means AWS setup from scratch |
| 3 | If gpt-oss is kept: rate limits | free tier, about 4 days; Groq Developer plan, about US$0.09 for all 400 | Developer plan. The free tier can't meet the Nov 19 to 21 relabelling window |
| 4 | `single_near` cap (§1.3 items 8 and 9) | keep the cap and cap `single_rand` too; or drop it for both | drop it for both. The reason for the cap was wrong (see item 8) |
| 5 | T19 lower bound for the joint baselines (§1.3 item 10) | 6 reproduction runs that save predictions; or bounds without those | the 6 reproductions. `run_joint` reproduces `joint_baseline_seed*.json` exactly (test_conditions test 1), so they add no new results |

Also worth doing before any relabelling: `data/labeled/` and `data/cache/` are gitignored. The frozen labelled file and the Flash-Lite cache exist only on this disk. A tar backup costs nothing.

---

## 1.1 Teacher labelling code

**1. Code, prompt, schema, cache.** `labeling/label_corpus.py`. Git shows one commit for the file (`4ba3657`), and the cache predates it.

- **Prompt version.** `PROMPT_VERSION = "v2"`, the variant **with** the rare-class hint ("CRITICAL - `per:acquaintance` is RARE. It appears in well under 1% of cases. ..."). The cache holds 400 Flash-Lite entries for each of v1 and v2. Rebuilding rows from v2 reproduces `data/labeled/dialogre_train.json` exactly (2,018 rows). v1 doesn't (2,026 rows). **The new teachers use v2.**
- **Schema.** `LABEL_SCHEMA`: an object with `labels`, an array of `{index: integer, relation: enum over the 37 DIALOGRE_RELATIONS}`. All fields are required and `additionalProperties` is false.
- **Request.** `temperature 0.0`, `max_tokens 2000`, `response_format` json_schema with `strict: true`. One call per dialogue.
- **Cache.** The key is `sha256(dialogue text + pair list + model + PROMPT_VERSION)`, stored at `data/cache/teacher/<2 hex>/<key>.json`. Entries store only `raw`, `model` and `prompt_version`: no usage and no request parameters.
- **Smoke-test bodies** were checked byte for byte against what `call_teacher` sends, for all 10 dialogues. The only difference is the appended reasoning fields.

**2. Separate cache per teacher: not as the code stands.** Changes needed before relabelling:

- (a) The cache directory is a module constant. New-model entries wouldn't collide (the key includes the model), but they'd share the directory. Make it `data/cache/teacher_{model_id}/` per teacher.
- (b) Cache entries record the reasoning setting, endpoint, temperature and usage.
- (c) Per-teacher endpoint and key. `default_base_url` sends every non-Gemini model to OpenAI's endpoint.
- (d) **A User-Agent header.** Groq sits behind Cloudflare, and urllib's default agent gets `403 error code: 1010`. With `User-Agent: capstone-labeller/1.0` it works.
- (e) **The output file.** `label_corpus` always writes `data/labeled/dialogre_train.json`. Running it for a new teacher would overwrite the frozen labelled file, whose row order the feature matrix depends on (see §1.3 item 1). It needs a per-teacher output path.
- (f) If gpt-oss is kept: retry on 400 and record the attempt count.

Resumable per dialogue: yes, one call and one cache entry per dialogue. The schema allows two entries for the same index, and `parse_labels` silently keeps the last. That happened 0 times in the smoke test; count it during relabelling.

**3. Groq docs for `openai/gpt-oss-20b`** (fetched today).

- **Strict mode:** "The following models support `strict: true`, which uses constrained decoding to guarantee schema-compliant output:" (the list includes `openai/gpt-oss-20b`). And: "With `strict: true`, the model uses **constrained decoding** to guarantee that the output will always match your schema exactly." Restriction: "All fields must be `required` and objects must set `additionalProperties: false`". Our schema complies. Arrays of objects under strict mode: not stated. *Observed: the guarantee failed once in 14 calls.*
- **Reasoning:** "openai/gpt-oss-20b and openai/gpt-oss-120b support 'low', 'medium', or 'high'. 'medium' is the default value." `include_reasoning`: "If false, the model's reasoning will not be included in the response." *Observed: with `include_reasoning: false`, the message has no `reasoning` key, and reasoning tokens count inside `completion_tokens`.*
- **Temperature:** range "0 - 2". The reasoning page recommends "0.5-0.7 to prevent repetitions or incoherent outputs". *Observed: 0 is accepted, but the output is not deterministic (§1.2).*
- **Rate limits:** "openai/gpt-oss-20b 30 1K 8K 200K" (RPM, RPD, TPM, TPD). The page calls these Developer base limits. This key's response headers report 1,000 requests and 8,000 tokens, which match. TPD isn't in the headers.
- **Price:** $0.075 input and $0.30 output per 1M tokens. Context 131,072, max output 65,536. No deprecation notice.

**Gemini docs** (for decision 1): "If you want to disable thinking, you can set `reasoning_effort` to `"none"` for 2.5 models." "Reasoning cannot be turned off for Gemini 2.5 Pro, Gemini 3, or Gemini 4 models." By default 2.5 Flash thinks and 2.5 Flash-Lite doesn't. Thinking tokens are billed as output. 2.5 Flash-Lite is "not deprecated and remains available through the API until further notice."

---

## 1.2 Smoke tests (dialogues 0 to 9)

**Gemini 2.5 Flash:** nothing to report beyond the 404 above, including the thinking-on control call.

**gpt-oss-20b on Groq** (`reasoning_effort: "low"`, `include_reasoning: false`): 14 calls, covering the 10 dialogues plus 3 re-requests and 1 retry.

| dialogue | pairs | status | labelled | out of set | prompt tok | completion tok (reasoning) |
|---|---|---|---|---|---|---|
| train_0000 | 6 | 200 | 6 | 0 | 1,664 | 596 (517) |
| train_0001 | 16 | 200 | 16 | 0 | 1,992 | 663 (470) |
| train_0002 | 1 | 200 | 1 | 0 | 1,529 | 281 (253) |
| train_0003 | 9 | 200 | 9 | 0 | 1,638 | 664 (556) |
| train_0004 | 6 | 200 | 6 | 0 | 1,500 | 589 (510) |
| train_0005 | 4 | 200 | 4 | 0 | 1,389 | 239 (180) |
| train_0006 | 5 | **400** empty generation, then 200 on retry | 5 | 0 | 1,538 | 434 (364) |
| train_0007 | 4 | 200 | 4 | 0 | 1,512 | 319 (262) |
| train_0008 | 4 | 200 | 4 | 0 | 1,609 | 214 (156) |
| train_0009 | 7 | 200 | 7 | 0 | 1,558 | 433 (341) |
| re-request 0000 | 6 | **400** enum violation at `/labels/2/relation` | - | (rejected) | - | - |
| re-request 0001 | 16 | 200 | 16 | 0 | 1,992 | 665 |
| re-request 0003 | 9 | 200 | 9 | 0 | 1,638 | 486 |

- **Successful responses:** 0 parse failures, 0 out-of-set labels, 0 duplicate or missing indices, every `finish_reason` was `stop`. The largest of the 400 dialogues has 21 pairs, so `max_tokens 2000` has room: the 16-pair dialogue used 663.
- **Multi-label:** the schema allows one entry per index, and the existing code drops gold-multi-label pairs at row build, as for Flash-Lite. The model never answered twice for one index.
- **Not deterministic at temperature 0:** on re-request, dialogue 1 kept 16 of 16 labels and dialogue 3 kept 5 of 9. The cache is the only record of gpt-oss labels; re-requesting won't reproduce them.
- **Agreement with gold** (single-label pairs; reported, not used): gpt-oss 14 of 60 (23%), against Flash-Lite v2 27 of 60 (45%) on the same pairs.
- **Cost and time for all 400**, scaled from prompt characters and pair counts: about 626K prompt and 153K completion tokens, 779K in all. Paid Developer tier: **about US$0.09**. Free tier: **about 3.9 days** at 200K TPD. 8K TPM alone would allow it in about 1.6 hours. Both are well under the US$5 stop line.
- The run hit 429s at 8K TPM; the `retry-after` waits were 3 to 13 s.

---

## 1.3 Read and report

**1. Rowset per teacher.** `conditions.intersection_rows(feats, ci)` works on any teacher label vector aligned to the frozen feature rows. One constraint to know about:

- **The feature matrix has no row keys.** Its rows follow the order of `data/labeled/dialogre_train.json`, and that row set is itself shaped by Flash-Lite: 2,144 pairs − 103 multi-label − 23 pairs Flash-Lite left unlabelled = 2,018.
- **Joining a new teacher:** its labels must be joined onto the 2,018 rows by (dialogue_id, subject, object). That key is unique (2,018 distinct). A row the new teacher doesn't label gets −1 and leaves I_T.
- **The 23 Flash-Lite-skipped pairs** have no features and stay out; re-encoding would break the frozen features. This is a second mild Flash-Lite advantage, alongside the 17-class one. It goes in the recap.

**2. Mixed-label conditions.** `train_rows(track, feats, ci, draw_seed)` returns (rows, labels), and both `run_joint` and `run_one` take the track by name. tmix/umix/single/fc tracks fit by extending `ALL_TRACKS` / `DRAWN_TRACKS` and adding branches. Bit-identity of `gold_I` / `teacher_I` / `perm_I` / `rand_I` against the saved RQ3 draws is enforced by `check_saved` and covered by test_conditions, which passes at HEAD. The new code inherits that check.

**3. Forward correction.** `train_joint` (`student.py:128`) and `train_joint_balanced` (`:209`) each build `nn.CrossEntropyLoss()` and call it on `model(Xtr[idx]), ytr[idx]`; the batch indices `idx` are in scope.

- **The hook:** an optional argument holding a matrix stack plus a per-row matrix id, defaulting to None. With None, the existing line runs unchanged and no extra RNG draw is made, so the default path stays bit-identical.
- **With a matrix:** loss = NLL of log(softmax(z) · T[id[idx]]). The per-row id gives `fc_S_relabel` its identity rows. Both joint functions can use it.

**4. Joint vs task order.** `run_joint` uses `load_split(seed)` only for `class_index`, which is identical for all three splits (checked). `build_eval_sets(seed)` gives dev (1,231 × 1152) and test (1,144 × 1152) arrays, X and y, that are identical across the three seeds (checked). So a joint run depends on the task order only through the init seed and the draw. Confirmed.

**5. Prototype space.** `regimes.ENTITY_COLS = slice(384, 1152)`, the subject and object blocks of `features.py:114`'s `[window | subject | object]`. The §2.4 prototype is a plain mean of `X[I][g == c, 384:1152]` in float64. That is not `regimes.prototype_eq4`, which is FKD's β-mixed prototype.

**6. Init seed scope.** `train_joint` and `train_joint_balanced` call `torch.manual_seed(seed)` and `np.random.seed(seed)` once at the top. That seed sets the weight init, the per-epoch `randperm` batch order (joint), and the `WeightedRandomSampler` draws (joint_balanced, from the global torch RNG). `run_joint` passes `seed if init is None else init`, and `init_seed_for(seed, 0)` is None, so r = 0 uses the task-order seed. Part B needs a new path that takes an explicit init seed and never passes None.

**7. Per-class counts in every I_T.** These need the relabelled data; they'll be computed after relabelling. For Flash-Lite's I (gold labels): alternate_names 221, girl/boyfriend 73, title 53, positive_impression 50, children 42, parents 42, spouse 38, roommate 36, friends 34, negative_impression 29, employee_or_member_of 16, other_family 16, age 15, org:employees_or_members 14, pet 13, visited_place 9, works 9. No class is at zero.

**8. `single_near` cap reachability.** Σ ⌊n_c / 2⌋ over the 16 source classes is 343, which is at least 282. The capped greedy reaches 282, and 8 classes end at their cap: children, friends, girl/boyfriend, negative_impression, parents, positive_impression, roommate, spouse.

**Correction:** the uncapped `single_near` empties no class. Its heaviest losses are roommate 28/36, children 30/42, friends 24/34 and negative_impression 20/29. Before the amendment I said it would probably empty whole classes. That was wrong, and the cap was adopted on that premise. The cap still binds, so it changes the row set; it's now a design choice, not a safety need. That is decision 4.

**9. `single_rand` against the cap.** The spec doesn't fix the draw yet. Under `default_rng(s + 100r).choice` of 282 from the 694 non-`other_family` rows, **all 9 draws** flip more than half of at least one class. Usually it's a small class by 1 to 3 rows (works 6/9, pet 8/13, org:employees_or_members 9/14), sometimes a larger one (friends 21/34, parents 23/42). So a capped `single_near` against an uncapped `single_rand` would differ in every draw. Cap both or neither.

**10. Label-space rule (§2.8).** `task_split.py:85` keeps a class with ≥ 15 train rows in both tracks. Group (a) is exactly the review's four: siblings (gold 62 / teacher 10), visitors_of_place (24 / 14), alumni (19 / 0), client (15 / 2). Test single-label rows:

| scope | dropped test rows | classes with test rows | accuracy scale factor 1144 / (1144 + N) |
|---|---|---|---|
| 17 + (a) | 125 (siblings 57, alumni 27, visitors_of_place 25, client 16) | 4 | 0.901 |
| 17 + (a) + (b) | + 152 (acquaintance 32, place_of_work 25, place_of_residence 23, residents_of_place 23, boss 12, neighbor 12, subordinate 11, dates 5, date_of_birth 3, major 3, schools_attended 1, students 1, origin 1) | 4 + 13 | 0.805 |
| + (c) `unanswerable` | + 388 | 1 | 0.632 |

Kept test rows: 1,144, matching the eval set. births_in_place and place_of_birth have no test rows.

**Gap:** `joint_baseline_seed*.json` stores per-class F1 and accuracy but no predictions or confusion counts. So the T19 macro-F1 **lower** bound, which needs per-class TP/FP/FN, can't be computed for the joint baselines from saved files. The accuracy values and the upper bound can. The Phase 7 replay runs save `test_pred` per task row, so their final rows are fine. That is decision 5.

**11. Run guard.**

- **Now:** `regimes.prereg_committed()` (`regimes.py:569`) refuses every run while PREREG at HEAD contains `____` or `YYYY-MM-DD`. `prereg_rq3.prereg_rq3_ready()` (`prereg_rq3.py:132`) also requires a parseable `rq3-scoring:` block, and `run_all.py:407` calls it for `--plan rq3`.
- **The mirror:** `continual/prereg_final.py` with `final_section()`, `parse_scoring()` for a `final-scoring:` block in the part B section, and `prereg_final_ready()`. It's called from new `run_all` plans (tolerance, teachers, correction, worst case, Part B), with `require_committed` as for RQ3.
- **Note:** because `prereg_committed` applies to every run, the part A commit must leave no `YYYY-MM-DD` in its heading.

---

**STOP (Gate 1).** Waiting on decisions 1 to 5 before PREREG part A, any code, or relabelling.

---

# Gate 1 follow-up (18 Nov 2026): decisions, 3.8 Flash smoke test, pre-relabelling work

The report above is committed as pipeline `ea2400f`. This section was added after Adithya's decisions on it.

## Decisions (Adithya, 18 Nov)

1. **Flash teacher:** `gemini-3.8-flash`, pinned. Try thinking level `minimal` first; if the API rejects it, use the lowest level it accepts and record it in the cache metadata and the deviation list. Same smoke checks as before, cost estimate included, with thinking tokens counted.
2. **gpt-oss-20b stays, with retries:** at most 3 attempts per dialogue. Log every 400 and every empty answer. A dialogue that fails all 3 stays unlabelled, is excluded like an abstention, and is counted in the recap. Declared as a deviation. The Llama fallback isn't used.
3. **Groq:** paid Developer plan.
4. **`single_near`:** no cap, on either worst-case track. Gate 2 still shows every class's count for every condition.
5. **T19:** run the 6 joint-baseline reproduction runs; each must match the saved per-class F1 exactly, or stop.

Before any relabelling: tar backup of `data/labeled/` and `data/cache/` with its sha256; the labeller writes each teacher to its own path; a test that the frozen labelled file's digest survives a labelling run; the User-Agent fix. After relabelling: commit a sha256 manifest of each new cache.

## 3.8 Flash smoke test (dialogues 0 to 9)

**Verdict: passes every check. Runs at thinking level `low`, because 3.8 Flash rejects `minimal`.**

**Thinking level.** The setting goes in `"extra_body": {"google": {"thinking_config": {"thinking_level": ...}}}` on Gemini's OpenAI-compatible endpoint. Four probe calls on dialogue 0:

| request | result |
|---|---|
| `thinking_level: "minimal"` in `extra_body` | **400**: "Thinking level MINIMAL is not supported for this model. Please retry with other thinking level." The model rejected the value, so the field is being read. |
| `minimal` as a top-level `google` key | 400: unknown field `google`. Wrong shape; not used. |
| `thinking_level: "low"` in `extra_body` | 200; total 1,503 = prompt 1,406 + completion 97, so 0 thinking tokens |
| no thinking setting (model default, `medium`) | 200 but **`finish_reason: length`**: 1,917 thinking tokens + 69 content tokens hit `max_tokens: 2000`, and the JSON was cut off |

The docs agree: "`minimal` is not supported and returns an error" (3.8 Flash model page); supported levels are low, medium (default) and high; reasoning "cannot be turned off for ... Gemini 3" models. **`low` is the lowest level 3.8 Flash accepts.** The usage block has no reasoning-tokens field, so thinking tokens are counted as total − prompt − completion. The default-level control shows that this difference does pick up thinking.

**Main run and repeat** (`low`, 20 calls, request body checked byte for byte against the labeller's plus the reasoning field):

| dialogue | pairs | prompt tok | completion tok | thinking tok (run / repeat) | labels changed on repeat |
|---|---|---|---|---|---|
| train_0000 | 6 | 1,406 | 97 | 0 / 0 | 0 |
| train_0001 | 16 | 1,727 | 256 | 0 / 0 | 1 |
| train_0002 | 1 | 1,271 | 20 / 18 | 410 / 757 | 1 |
| train_0003 | 9 | 1,362 | 134 | 0 / 0 | 0 |
| train_0004 | 6 | 1,220 | 98 / 97 | 0 / 0 | 1 |
| train_0005 | 4 | 1,104 | 62 | 0 / 0 | 0 |
| train_0006 | 5 | 1,269 | 80 | 0 / 0 | 0 |
| train_0007 | 4 | 1,245 | 60 | 0 / 0 | 0 |
| train_0008 | 4 | 1,359 | 64 | 0 / 0 | 0 |
| train_0009 | 7 | 1,277 | 108 / 186 | 0 / 0 | 2 |

- **All 20 calls returned 200** with `finish_reason: stop`. 0 parse failures, **0 labels outside the 37**, 0 duplicate, missing or out-of-range indices. Every pair labelled (62 of 62, both runs). No 429s.
- **Thinking at `low` is mostly zero:** 18 of 20 calls reported none; dialogue 2 thought 410, then 757 tokens.
- **Not deterministic at temperature 0:** 5 of 62 labels changed on the repeat, across 4 dialogues, three of which had zero thinking tokens both times. Same as gpt-oss: **the cache is the only record of its labels.**
- **`max_tokens: 2000` covers thinking as well as the answer.** At `low` the most used was 757 + 18. The largest of the 400 dialogues has 21 pairs, about 340 answer tokens, which leaves about 1,650 for thinking. A truncated answer counts as a failed attempt under the retry rule (below).
- **Agreement with gold** (single-label pairs; reported, not used): **38 of 60 (63%)**, repeat 37 of 60. Same pairs: Flash-Lite v2 27 of 60 (45%), gpt-oss 14 of 60 (23%). 3.8 Flash agrees with Flash-Lite on 17 of 60. I have not summarised its label distribution, since PREREG line 18 predicts it; the raw labels are in `final_gate1/smoke_flash38*.json`.
- Responses carry an `extra_content.google.thought_signature` (an opaque reasoning token for multi-turn use). The labeller ignores it.

**Cost and time for all 400.** Price: $0.75 per 1M input and $3.75 per 1M output, thinking included in output (through Dec 31, 2026; both double on Jan 1, 2027). Scaled from prompt characters and pair counts, as for gpt-oss:

| | tokens | cost |
|---|---|---|
| expected: 520K prompt, 35K completion, 23K thinking (mean) | 579K | **about US$0.61** |
| if every dialogue thought 757 tokens | | US$1.66 |
| hard ceiling, one pass: every call uses all 2,000 output tokens | | US$3.39 |

**All three are under the US$5 stop line.** About 28 minutes of wall time at 1 s between calls. The expected cost is roughly ₹50 of the ~₹489 Gemini balance. Model status: stable, no deprecation date listed.

## Pre-relabelling work (done)

**Backup.** `data/backups/labeled_cache_pre_relabel_20261118.tar.gz` (gitignored), archive sha256 `224695bd3ae024b01d7e2d49f970310e2d4a66064ab21083b501e11803f85db3`. It covers 801 files: the frozen labelled file and the 800 Flash-Lite cache entries. Per-file hashes are in `final_gate1/backup_pre_relabel.txt`. Extracted and checked: all 801 match. Frozen labelled file sha256 `861f403f…a2d1dc`; Flash-Lite cache digest `dfddab49…eb4b`. **It's on the same disk; copy it somewhere else.**

**Labeller (`labeling/label_corpus.py`).**
- A `TEACHERS` registry, one entry per teacher. All three share the prompt, schema, temperature and max_tokens; each has its own model, endpoint, key and reasoning fields. An unregistered model is refused.
- **Flash-Lite is read-only.** Its request body is byte for byte what it was before, and its cache key and directory are unchanged. A cache miss refuses without making a call, and `write_cache` refuses its directory.
- **Each teacher writes to its own path:**
  - output in `data/labeled/<slug>/dialogre_<split>.json`
  - cache in `data/cache/teacher_cache/<slug>/`
  - nothing writes `data/labeled/dialogre_train.json`; `output_path` refuses it explicitly.
- **User-Agent** `capstone-labeller/1.0` on every request. It's a header, so request bodies are unchanged.
- **Retry rule.** Up to 3 definitive answers per dialogue. These count as failed attempts:
  - any HTTP status other than 429 or 5xx
  - an empty answer
  - a truncated answer (`finish_reason: length`)
  - unparseable JSON
  - a label outside the 37

  429s, 5xx and network errors back off and don't count. If they outlast the backoff, the dialogue is deferred and picked up on rerun. Every attempt goes into an append-only `attempts.jsonl` in the teacher's cache directory, with the full error text. On resume, attempts logged by an interrupted run count toward the 3. A dialogue that fails 3 times is cached as `failed`, gives no rows, is listed in the summary, and is never requested again.
  - **Applied to 3.8 Flash as well as gpt-oss.** That's my call, not one of the decisions: truncation is a real failure mode for a thinking model. It's one number in `TEACHERS` if you'd rather Flash get a single attempt.
- **Cache metadata** on every new entry:
  - model, endpoint, prompt version
  - temperature and max_tokens, read off the bytes actually sent
  - the reasoning fields, plus a readable setting (`thinking_level=low`, `reasoning_effort=low`)
  - usage, finish reason, answer checks, the attempts, and the labeller's git hash

  An entry made under other settings is refused on reuse.
- **After each run,** `results/teacher_caches/<slug>_train_summary.json` and `results/teacher_caches/<slug>.sha256` are written. The summary has the recap counts: failed dialogues, attempt outcomes, attempts per dialogue, transport errors and usage totals. The `.sha256` file covers every cache file, attempt log included, in `shasum -a 256 -c` format. Both get committed after relabelling.
- **PREREG guard.** A new teacher's full run refuses unless PREREG.md at HEAD has a `## Final packet, part A` section with lines 18, 19 and 20 and no `____` or `YYYY-MM-DD` in it. Checked live: it refuses now. Dry runs are allowed.
- `continual/export_paper.py`: one source-line anchor moved from `raw = call_teacher(` to `entry = request_dialogue(`. Its cache rebuild still reproduces the frozen 2,018 rows exactly.

**Tests.** New `tests/test_labeller.py`, 48 checks, no network (urlopen is faked). It covers:
- the frozen file and Flash-Lite cache digests, recorded as literals, checked before and after labelling runs of all three teachers
- a copy of the frozen file in the run's output directory, untouched
- per-teacher paths
- the Flash-Lite rebuild equal to the frozen rows
- request bytes, the User-Agent and endpoints
- every branch of the retry rule
- metadata, the manifest, and the part A guard

All six suites pass: test_fkd 59, test_conditions 106, test_harness 16, test_parsers 38, test_pipeline_fixes 87, test_labeller 48 (354).

**Live check through the new code**: one call per new teacher on dialogue 0, cached to the scratchpad, logs in `final_gate1/live_check/`.
- 3.8 Flash: ok first time.
- gpt-oss: **the same enum violation on dialogue 0 again** (attempt 1, HTTP 400), then ok on attempt 2. With the error text no longer cut off, the value it tried is `per:students` (twice). That isn't one of the 37; the real label is `org:students`. Groq returns the whole failed generation, and the attempt log keeps it, so the recap can report gpt-oss's invalid-label rate.

## Relabelling commands (after PREREG part A is committed)

```
caffeinate -i venv/bin/python -m labeling.label_corpus --model gemini-3.8-flash --limit 400
caffeinate -i venv/bin/python -m labeling.label_corpus --model openai/gpt-oss-20b --limit 400
```

Both resume where they stopped. Then commit `results/teacher_caches/`, and back up the two new caches the same way. The manifests prove what the caches held, but they can't restore them.

**STOP.** Next: Adithya writes and commits PREREG part A (lines 18 to 20). No relabelling before that commit.
