export default async function run(page, ui) {
  await page.waitForTimeout(2500); // let entrance animations finish
  await page.screenshot({ path: "shots/home.png", fullPage: false });
  return "ok";
}
