// Screenshot the app at 1280 px wide with real data, using the installed Google
// Chrome (playwright-core, no browser download). The backend and `npm run dev`
// must be running.
//
//   node scripts/screenshot.mjs <out_dir> ask graph meetings meeting
//   node scripts/screenshot.mjs <out_dir> --state backend_down ask graph meetings meeting
//
// --state <name> takes plain page loads (no interaction) and names files
// <screen>_<state>.png, for the error-state checks.
import { chromium } from "playwright-core";
import { mkdirSync } from "node:fs";
import { join } from "node:path";

const BASE = process.env.APP_URL ?? "http://127.0.0.1:5173";
const args = process.argv.slice(2);
const outDir = args.shift();
let state = null;
if (args[0] === "--state") { args.shift(); state = args.shift(); }
const names = args.length ? args : ["ask", "graph", "meetings", "meeting"];

const SHOTS = {
  ask: {
    file: "04_ask", path: "/ask",
    run: async (page) => {
      await page.fill("#q", "What GPU prices were mentioned across all meetings?");
      await page.click("button[type=submit]");
      await page.waitForSelector(".answer-article", { timeout: 120000 });
    },
  },
  ask_datamining: {
    file: "04_ask_demo_data_mining", path: "/ask",
    run: async (page) => {
      await page.fill("#q", "How did the decision on the Data Mining course change from meeting 3 to meeting 5?");
      await page.click("button[type=submit]");
      await page.waitForSelector(".answer-article", { timeout: 120000 });
    },
  },
  ask_cafeteria: {
    file: "04_ask_demo_cafeteria", path: "/ask",
    run: async (page) => {
      await page.fill("#q", "How much was approved for the cafeteria renovation?");
      await page.click("button[type=submit]");
      await page.waitForSelector(".answer-article", { timeout: 120000 });
    },
  },
  graph: {
    file: "03_graph", path: "/graph?entity=Applied%20Deep%20Learning",
    run: async (page) => {
      await page.waitForSelector(".cy canvas", { timeout: 60000 });
      await page.waitForSelector(".graph-panel h2", { timeout: 60000 });
      await page.waitForTimeout(1500);
    },
  },
  meetings: {
    file: "01_meetings", path: "/",
    run: async (page) => { await page.waitForSelector("table.data tbody tr", { timeout: 60000 }); },
  },
  meeting: {
    file: "02_meeting", path: "/meetings/meeting_004?u=21",
    run: async (page) => {
      await page.waitForSelector(".tri", { timeout: 60000 });
      await page.waitForTimeout(800);
    },
  },
};

mkdirSync(outDir, { recursive: true });
const browser = await chromium.launch({ channel: "chrome", headless: true });
try {
  for (const name of names) {
    const s = SHOTS[name];
    if (!s) throw new Error(`unknown screen ${name}`);
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 1 });
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    await page.goto(BASE + s.path, { waitUntil: state ? "load" : "networkidle" });
    if (state) await page.waitForTimeout(2500);
    else await s.run(page);
    const file = join(outDir, `${s.file}${state ? "_" + state : ""}.png`);
    await page.screenshot({ path: file, fullPage: true });
    const text = (await page.locator("main").innerText().catch(() => "")).trim();
    console.log(`${file}  main text: ${text.length} chars${errors.length ? "  PAGE ERRORS: " + errors.join(" | ") : ""}`);
    if (!text) console.log("  !! BLANK main element");
    await page.close();
  }
} finally {
  await browser.close();
}
