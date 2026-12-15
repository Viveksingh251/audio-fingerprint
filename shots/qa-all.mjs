export default async function run(page, ui) {
  // Fresh state: skip onboarding, force dark theme
  await page.evaluate(() => {
    localStorage.setItem("shazamify-onboarded", "1");
    localStorage.setItem("shazamify-theme", "dark");
  });
  await page.reload();
  await page.waitForSelector("h1");
  await page.waitForTimeout(2500);
  await page.screenshot({ path: "shots/r-home.png" });

  for (const [route, file] of [
    ["/library", "r-library"],
    ["/history", "r-history"],
    ["/settings", "r-settings"],
  ]) {
    await page.goto(`http://localhost:3000${route}`);
    await page.waitForTimeout(2200);
    await page.screenshot({ path: `shots/${file}.png` });
  }
  return "done";
}
