// Force dark theme via localStorage, then screenshot each page.
export default async function run(page) {
  await page.goto("http://localhost:3000/", { waitUntil: "domcontentloaded" });
  await page.evaluate(() => localStorage.setItem("shazamify-theme", "dark"));
  const pages = ["/", "/library", "/history", "/settings"];
  const results = [];
  for (const p of pages) {
    await page.goto(`http://localhost:3000${p}`, { waitUntil: "networkidle" });
    await page.waitForTimeout(1600);
    const name = p === "/" ? "home" : p.slice(1);
    await page.screenshot({ path: `C:/Users/Vivek Singh/OneDrive/Shazam/shots/dark-${name}.png` });
    results.push(p);
  }
  // Light mode check for the Library page (contrast audit)
  await page.evaluate(() => localStorage.setItem("shazamify-theme", "light"));
  await page.goto("http://localhost:3000/library", { waitUntil: "networkidle" });
  await page.waitForTimeout(1600);
  await page.screenshot({ path: "C:/Users/Vivek Singh/OneDrive/Shazam/shots/light-library.png" });
  await page.evaluate(() => localStorage.setItem("shazamify-theme", "dark"));
  return results;
}
