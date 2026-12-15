export default async function run(page, ui) {
  // Simulate a returning user with saved streak + theme, like a real session
  await page.evaluate(() => {
    localStorage.setItem("shazamify-onboarded", "1");
    localStorage.setItem("shazamify-theme", "dark");
  });
  await page.reload();
  await page.waitForSelector("h1");
  await page.waitForTimeout(2500);
  await page.screenshot({ path: "shots/hydration-check.png" });
  return { title: await page.title(), streakVisible: (await page.textContent("main")).includes("Game Hub") };
}
