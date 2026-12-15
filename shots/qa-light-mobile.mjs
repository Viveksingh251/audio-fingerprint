export default async function run(page, ui) {
  await page.evaluate(() => {
    localStorage.setItem("shazamify-onboarded", "1");
    localStorage.setItem("shazamify-theme", "light");
  });
  await page.goto("http://localhost:3000/");
  await page.waitForSelector("h1");
  await page.waitForTimeout(2200);
  await page.screenshot({ path: "shots/light-home.png" });

  // Mobile viewport, dark
  await page.setViewportSize({ width: 390, height: 844 });
  await page.evaluate(() => {
    localStorage.setItem("shazamify-theme", "dark");
  });
  await page.reload();
  await page.waitForTimeout(2200);
  await page.screenshot({ path: "shots/mobile-home.png" });
  return "done";
}
