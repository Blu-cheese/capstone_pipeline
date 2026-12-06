// Screenshots of the six screens and the states in docs/TRACK_A_UI_FINAL.md
// section 3, at 1280 px, with the installed Chrome (playwright-core).
//
//   node scripts/screenshot_final.mjs <out_dir> <canned_dir> [names...]
//
// Needs `npm run dev` (Vite) and a backend. Nothing here calls an LLM:
//   - the Ask answer is the saved real response results/track_a/gpu_answer_now.json,
//     served by Playwright in place of POST /api/ask;
//   - the waiting / extracting jobs are JSON the real job runner produced with
//     fakes (<canned_dir>/job_waiting.json, job_extracting.json);
//   - the parse-failure state is a real upload of demo/broken_transcript.txt,
//     which fails at parse before any LLM call.
import { chromium } from "playwright-core";
import { mkdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";

const BASE = process.env.APP_URL ?? "http://127.0.0.1:5173";
const [outDir, cannedDir, ...only] = process.argv.slice(2);
const REPO = resolve(process.cwd(), "../..");
const json = (p) => JSON.parse(readFileSync(p, "utf-8"));
const waiting = json(join(cannedDir, "job_waiting.json"));
const extracting = json(join(cannedDir, "job_extracting.json"));
const gpu = json(join(REPO, "results/track_a/gpu_answer_now.json"));
const nothing = {
  ...gpu, question: "How much was spent on the new library building?", mode: "retrieval", cypher: { ...gpu.cypher, row_count: 0 },
  rows: [], chunks: [],
  answer: { meetings: gpu.answer.meetings.map((m) => ({ ...m, status: "no_match", lines: [], mode: "retrieval",
                                                        reason: "retrieved excerpts did not answer the question" })),
            no_match: gpu.answer.meetings.map((m) => m.meeting_id), lines_returned: 0, lines_dropped_uncited: 0 },
};
const fulfill = (body) => (route) => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
const jobRoutes = (job) => async (page) => {
  await page.route("**/api/jobs/current", fulfill({ job }));
  await page.route(`**/api/jobs/${job.job_id}`, fulfill(job));
};

const SHOTS = [
  { name: "meetings", file: "01_meetings", path: "/", ready: "table.data tbody tr",
    before: async (page) => page.route("**/api/jobs/current", fulfill({ job: null })) },
  { name: "meetings_extracting", file: "01b_meetings_tracker_extracting", path: "/", before: jobRoutes(extracting),
    ready: "text=window 7 of 14" },
  { name: "meetings_waiting", file: "01c_meetings_tracker_waiting", path: "/", before: jobRoutes(waiting), ready: "text=Review now" },
  { name: "confirm", file: "02_confirm_speakers", path: `/jobs/${waiting.job_id}/speakers`, before: jobRoutes(waiting),
    ready: ".voice" },
  { name: "meeting", file: "03_meeting", path: "/meetings/meeting_004?u=21", ready: ".tri", wait: 800 },
  { name: "graph", file: "04_graph", path: "/graph?entity=Applied%20Deep%20Learning", ready: ".graph-panel h2", wait: 1500 },
  { name: "ask", file: "05_ask", path: "/ask",
    before: async (page) => page.route("**/api/ask", fulfill(gpu)),
    run: async (page) => { await page.fill("#q", gpu.question); await page.click("button[type=submit]"); },
    ready: "#q", ready2: ".answer-article" },
  { name: "ask_nothing", file: "06e_state_ask_nothing_found", path: "/ask",
    before: async (page) => page.route("**/api/ask", fulfill(nothing)),
    run: async (page) => { await page.fill("#q", nothing.question); await page.click("button[type=submit]"); },
    ready: "#q", ready2: "text=Nothing is made up" },
  { name: "graph_cap", file: "06d_state_graph_cap", path: "/graph",
    before: async (page) => page.route("**/api/graph?**", async (route) => {
      const r = await route.fetch(); const g = await r.json();
      await route.fulfill({ response: r, json: { ...g, capped: true, cap: 500,
        cap_notice: "Showing the 500 highest-degree entities of more. Filter by meeting or type to see the rest." } });
    }), ready: "text=500 highest-degree" , wait: 1200 },
  { name: "empty", file: "06c_state_empty_graph", path: "/",
    before: async (page) => {
      await page.route("**/api/health", fulfill({ backend: "ok", graph_name: "demo copy", neo4j: { reachable: true, version: "5.26.24 community" },
                                                  graph: { entities: 0, chunks: 0 } }));
      await page.route("**/api/meetings", fulfill({ meetings: [], summary: { meetings: 0, entities: 0, relations: 0, speakers: 0,
        discussed: 0, discussed_share: null }, graph_name: "demo copy", measured: { text: "" }, jobs: [],
        pipeline: { label: "Last pipeline run", stages: [], parse_checks: [], warnings: [], model: "", adherence_pct: 0 } }));
      await page.route("**/api/jobs/current", fulfill({ job: null }));
    }, ready: "text=The graph is empty" },
  { name: "backend_down", file: "06a_state_backend_down", path: "/", ready: "table.data tbody tr",
    run: async (page) => { await page.route("**/api/**", (r) => r.abort()); },
    ready2: "text=is not reachable", timeout2: 20000 },
  { name: "neo4j_down", file: "06b_state_neo4j_down", path: "/graph?entity=Applied%20Deep%20Learning", ready: ".graph-panel h2",
    run: async (page) => { await page.route("**/api/health", fulfill({ backend: "ok", graph_name: "measured",
      neo4j: { reachable: false, version: null } })); },
    ready2: "text=Neo4j is not reachable", timeout2: 20000 },
  // Last: a real upload of the broken transcript. It must fail at parse, before any LLM call.
  { name: "parse_fail", file: "06f_state_job_failed_at_parse", path: "/", ready: "table.data tbody tr",
    run: async (page) => {
      await page.setInputFiles(".dropzone input[type=file]", join(REPO, "demo/broken_transcript.txt"));
      await page.fill("input[placeholder='meeting_006']", "broken_demo");
      await page.fill("#att-input", "Jayashree"); await page.keyboard.press("Enter");
      await page.click("button[type=submit]");
    }, ready2: "text=Failed at Parse", timeout2: 30000 },
];

mkdirSync(outDir, { recursive: true });
const browser = await chromium.launch({ channel: "chrome", headless: true });
let failures = 0;
try {
  for (const s of SHOTS.filter((x) => !only.length || only.includes(x.name))) {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 1 });
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    try {
      if (s.before) await s.before(page);
      await page.goto(BASE + s.path, { waitUntil: "networkidle" });
      await page.waitForSelector(s.ready, { timeout: 60000 });
      if (s.run) await s.run(page);
      if (s.ready2) await page.waitForSelector(s.ready2, { timeout: s.timeout2 ?? 60000 });
      if (s.wait) await page.waitForTimeout(s.wait);
      const file = join(outDir, `${s.file}.png`);
      await page.screenshot({ path: file, fullPage: true });
      const text = (await page.locator("main").innerText().catch(() => "")).trim();
      console.log(`OK   ${s.file}  (${text.length} chars)${errors.length ? "  PAGE ERRORS: " + errors.join(" | ") : ""}`);
      if (!text) { console.log("  !! BLANK main element"); failures++; }
      if (errors.length) failures++;
    } catch (e) {
      failures++;
      console.log(`FAIL ${s.file}: ${String(e).split("\n")[0]}`);
      await page.screenshot({ path: join(outDir, `${s.file}_FAILED.png`), fullPage: true }).catch(() => {});
    }
    await page.close();
  }
} finally {
  await browser.close();
}
process.exit(failures ? 1 : 0);
