// Open the dev-overlay issues panel on the home page and dump details.
export default async function run(page) {
  await page.goto("http://localhost:3000/", { waitUntil: "networkidle" });
  await page.evaluate(() => localStorage.setItem("shazamify-onboarded", "1"));
  await page.reload({ waitUntil: "networkidle" });
  await page.waitForTimeout(2500);
  const clicked = await page.evaluate(() => {
    for (const el of document.querySelectorAll("nextjs-portal")) {
      const root = el.shadowRoot;
      const btn = root?.querySelector("button");
      if (btn) {
        btn.click();
        return true;
      }
    }
    return false;
  });
  await page.waitForTimeout(1200);
  const detail = await page.evaluate(() => {
    const texts = [];
    document.querySelectorAll("nextjs-portal").forEach((el) => {
      const root = el.shadowRoot;
      if (!root) return;
      root.querySelectorAll("[data-nextjs-dialog], [role='dialog']").forEach((d) => {
        const t = d.textContent?.trim();
        if (t) texts.push(t.slice(0, 900));
      });
    });
    return texts;
  });
  return { clicked, detail };
}
