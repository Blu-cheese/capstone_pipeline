// Run 4: screenshots of the six screens (docs/TRACK_A_UI_FINAL.md section 3) on
// the DEMO COPY, as the panel will see them, at 1280 px, with the installed Chrome.
//
//   node scripts/screenshot_demo_final.mjs <out_dir> [names...]
//
// Needs Vite on :5173 and the backend on :8000 on the demo copy (it refuses
// otherwise). Real unless noted:
//   - Meetings: real page; /jobs/current served as null, as it is from 30 minutes
//     after the last job (the smoke test's failed upload would sit in the tracker).
//   - Confirm speakers: a real waiting job needs a naming call, which run 4 doesn't
//     make. It serves the real meeting_003 reprocess job from run 2 (demo copy,
//     results/track_a/jobs/4794f2cbe22a/job.json: the model's proposal, sources and
//     warnings as the naming call returned them), rewound to its waiting state.
//   - Ask: a live POST /ask of the showcase question (P18); nothing-found: a live
//     /ask of an uncovered topic.
//   - Job failed at Parse: the real failed job left by scripts/demo_smoke.sh (shown
//     by /jobs/current for 30 minutes), so run this within 30 minutes of it.
//   - Backend down (aborted /api), Neo4j down, empty graph and the 500-node cap are
//     served responses, as in run 1.
// Never uploads anything.
import { chromium } from "playwright-core";
import { mkdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";

const BASE = process.env.APP_URL ?? "http://127.0.0.1:5173";
const API = "http://127.0.0.1:8000";
const [outDir, ...only] = process.argv.slice(2);
const REPO = resolve(process.cwd(), "../..");

const health = await (await fetch(API + "/health")).json();
if (health.graph_name !== "demo copy" || !health.neo4j?.reachable) {
  console.log(`REFUSED: the backend is not on a reachable demo copy: ${JSON.stringify(health)}`);
  process.exit(2);
}

const real003 = JSON.parse(readFileSync(join(REPO, "results/track_a/jobs/4794f2cbe22a/job.json"), "utf-8"));
const stages = Object.fromEntries(Object.entries(real003.stages).map(([k, v]) => {
  if (k === "diarize" || k === "parse") return [k, v];
  if (k === "confirm_speakers") return [k, { ...v, status: "waiting", counter: null, finished_at: null, elapsed_s: null }];
  return [k, { ...v, status: "pending", counter: null, started_at: null, finished_at: null, elapsed_s: null, warnings: [] }];
}));
const waiting = { ...real003, status: "waiting", stages, current_stage: "confirm_speakers", confirmed: null, result: null,
                  error: null, finished_at: null, nothing_written: false, elapsed_s: 4.0 };

const fulfill = (body) => (route) => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
const noJob = async (page) => page.route("**/api/jobs/current", fulfill({ job: null }));
const askLive = (q) => async (page) => { await page.fill("#q", q); await page.click("button[type=submit]"); };

const SHOTS = [
  { name: "meetings", file: "01_meetings", path: "/", before: noJob, ready: "table.data tbody tr" },
  { name: "confirm", file: "02_confirm_speakers", path: `/jobs/${waiting.job_id}/speakers`, ready: ".voice",
    before: async (page) => {
      await page.route("**/api/jobs/current", fulfill({ job: waiting }));
      await page.route(`**/api/jobs/${waiting.job_id}`, fulfill(waiting));
    } },
  { name: "meeting", file: "03_meeting", path: "/meetings/meeting_004?u=21", before: noJob, ready: ".tri", wait: 800 },
  { name: "graph", file: "04_graph", path: "/graph?entity=Applied%20Deep%20Learning", before: noJob,
    ready: ".graph-panel h2", wait: 1500 },
  { name: "ask", file: "05_ask", path: "/ask", before: noJob, ready: "#q",
    run: askLive("How did the capstone phase one timeline change across meetings?"), ready2: ".answer-article",
    wait: 500 },
  { name: "parse_fail", file: "06a_state_job_failed_at_parse", path: "/", ready: "text=Failed at Parse" },
  { name: "ask_nothing", file: "06b_state_ask_nothing_found", path: "/ask", before: noJob, ready: "#q",
    run: askLive("What budget was approved for the cafeteria renovation?"), ready2: "text=Nothing is made up" },
  { name: "backend_down", file: "06c_state_backend_down", path: "/", before: noJob, ready: "table.data tbody tr",
    run: async (page) => { await page.route("**/api/**", (r) => r.abort()); },
    ready2: "text=is not reachable", timeout2: 20000 },
  { name: "neo4j_down", file: "06d_state_neo4j_down", path: "/graph?entity=Applied%20Deep%20Learning", before: noJob,
    ready: ".graph-panel h2",
    run: async (page) => { await page.route("**/api/health", fulfill({ ...health, neo4j: { reachable: false, version: null } })); },
    ready2: "text=Neo4j is not reachable", timeout2: 20000 },
  { name: "empty", file: "06e_state_empty_graph", path: "/",
    before: async (page) => {
      await page.route("**/api/health", fulfill({ ...health, graph: { entities: 0, chunks: 0 } }));
      await page.route("**/api/meetings", fulfill({ meetings: [], summary: { meetings: 0, entities: 0, relations: 0, speakers: 0,
        discussed: 0, discussed_share: null }, graph_name: "demo copy", measured: { text: "" }, jobs: [],
        pipeline: { label: "Last pipeline run", stages: [], parse_checks: [], warnings: [], model: "", adherence_pct: 0 } }));
      await noJob(page);
    }, ready: "text=The graph is empty" },
  { name: "graph_cap", file: "06f_state_graph_cap", path: "/graph",
    before: async (page) => {
      await noJob(page);
      await page.route("**/api/graph?**", async (route) => {
        const r = await route.fetch(); const g = await r.json();
        await route.fulfill({ response: r, json: { ...g, capped: true, cap: 500,
          cap_notice: "Showing the 500 highest-degree entities of more. Filter by meeting or type to see the rest." } });
      });
    }, ready: "text=500 highest-degree", wait: 1200 },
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
      if (s.ready2) await page.waitForSelector(s.ready2, { timeout: s.timeout2 ?? 90000 });
      if (s.wait) await page.waitForTimeout(s.wait);
      await page.screenshot({ path: join(outDir, `${s.file}.png`), fullPage: true });
      const text = (await page.locator("main").innerText().catch(() => "")).trim();
      const badge = (await page.locator("header").innerText().catch(() => "")).replace(/\s+/g, " ").slice(0, 80);
      console.log(`OK   ${s.file}  (${text.length} chars; header: ${badge})${errors.length ? "  PAGE ERRORS: " + errors.join(" | ") : ""}`);
      if (!text) { console.log("  !! BLANK main element"); failures++; }
      if (errors.length) failures++;
    } catch (e) {
      failures++;
      console.log(`FAIL ${s.file}: ${String(e).split("\n")[0]}`);
    }
    await page.close();
  }
} finally {
  await browser.close();
}
process.exit(failures ? 1 : 0);
