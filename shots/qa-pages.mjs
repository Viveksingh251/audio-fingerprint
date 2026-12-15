// QA all pages: screenshot each + collect overlay issues.
import { mkdirSync } from "node:fs";

const SHOTS = "C:/Users/Vivek Singh/OneDrive/Shazam/shots";
mkdirSync(SHOTS, { recursive: true });

const pages = ["/", "/library", "/history", "/settings"];
const results = [];

export default async function run(page) {
  for (const p of pages) {
    await page.goto(`http://localhost:3000${p}`, { waitUntil: "networkidle" });
    await page.waitForTimeout(1800);
    const issues = await page.evaluate(() => {
      const out = [];
      document.querySelectorAll("nextjs-portal").forEach((el) => {
        const root = el.shadowRoot;
        if (!root) return;
        const badge = root.querySelector("[data-nextjs-dev-tools-button], button");
        const txt = badge?.textContent?.match(/\d+/);
        if (txt) out.push(txt[0] + " issue(s)");
      });
      return out;
    });
    const name = p === "/" ? "home" : p.slice(1);
    await page.screenshot({ path: `${SHOTS}/pg-${name}.png` });
    results.push({ page: p, issues, title: await page.title() });
  }
  return results;
}
