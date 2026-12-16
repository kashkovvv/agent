import { test, expect, type Page } from "@playwright/test";

async function snap(page: Page, name: string) {
  if (process.env.SCREENSHOTS) {
    await page.mouse.move(0, 0);
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(140);
    await page.screenshot({
      path: (process.env.SHOT_DIR || "../docs/screenshots/") + name + ".png",
      animations: "disabled",
      caret: "hide",
    });
  }
}
async function demo(page: Page, scenario: string) {
  await page.getByText("Настройки", { exact: true }).click();
  await page.locator("dialog").getByText("Демо", { exact: true }).click();
  await page.locator("dialog select").selectOption(scenario);
  await page.getByText("Применить").click();
  await expect(page.locator(".demoBar")).toBeVisible();
  await page.getByLabel("Отправить").click();
}
test.beforeEach(async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("Сервер подключён")).toBeVisible();
});
test("clarify, delegate, return to a session and copy", async ({
  page,
  context,
}) => {
  await snap(page, "workspace");
  await page.setViewportSize({ width: 1920, height: 1080 });
  await expect(
    page.getByRole("heading", { name: "Над чем поработаем?" }),
  ).toBeInViewport();
  await snap(page, "wide");
  await page.setViewportSize({ width: 1440, height: 900 });
  await demo(page, "clarification");
  await page.locator("#answer0").fill("CSV");
  await page.locator("#answer1").fill("Список словарей");
  await page.getByText("Реши сам").last().click();
  await expect(page.locator("#answer1")).toBeDisabled();
  await page.getByText("Ответить самому").click();
  await expect(page.locator("#answer1")).toHaveValue("Список словарей");
  await snap(page, "clarification");
  await page.getByText("Продолжить").click();
  await expect(page.locator(".code")).toContainText("export_report");
  await expect(page.locator(".context")).toContainText("CSV");
  await page.locator(".timeline summary").first().click();
  await expect(page.locator(".data").first()).toBeVisible();
  await snap(page, "inspector");
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.locator(".code button").click();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toContain(
    "def export_report",
  );
  await page.getByLabel("Номер хода").selectOption("0");
  await expect(page.locator(".status")).toContainText("Ждёт ответа");
  await page.reload();
  await expect(page.locator("article")).toHaveCount(2);
  await page.keyboard.press("Control+k");
  await expect(page.locator(".intro")).toBeVisible();
  await page.locator(".session button").first().click();
  await expect(page.locator(".code")).toBeVisible();
});
test("review markdown and responsive layout", async ({ page }) => {
  await demo(page, "review");
  await expect(page.locator("table")).toContainText("ZeroDivisionError");
  await snap(page, "review");
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(page.locator(".sidebar")).not.toBeVisible();
  await expect(page.locator(".inspector")).not.toBeVisible();
  await snap(page, "review-mobile");
  await page.getByLabel("Инспектор").click();
  await expect(page.locator(".timeline")).toBeVisible();
  await page.keyboard.press("Escape");
  await page.getByLabel("Открыть меню").click();
  await page.locator(".sidebar .new").click();
  await expect(page.getByLabel("Отправить")).toBeInViewport();
  expect(await page.evaluate(() => document.body.scrollWidth)).toBe(390);
});
test("stop and retry testing", async ({ page }) => {
  await page.setViewportSize({ width: 1366, height: 768 });
  await demo(page, "testing");
  await page.getByLabel("Остановить").click();
  await expect(page.getByText("Повторить")).toBeVisible();
  await page.getByText("Повторить").click();
  await expect(page.locator(".code")).toContainText("pytest");
  await expect(page.locator(".prose")).toContainText("Python не запускался");
  await snap(page, "testing");
  await page.locator(".chosen").hover();
  await page.locator(".chosen .del").click();
  await page.locator("dialog").getByText("Удалить", { exact: true }).click();
  await expect(page.locator(".intro")).toBeVisible();
});
test("offline and error feedback without live API", async ({ page }) => {
  await page.getByText("Проверить код", { exact: true }).click();
  await expect(
    page.getByRole("switch", { name: "Ревью кода" }),
  ).toHaveAttribute("aria-checked", "true");
  await page.getByLabel("Задача").press("Shift+Enter");
  await page.route("**/api/sessions", (route) =>
    route.fulfill({ status: 409, json: { detail: "Агент занят" } }),
  );
  await page.getByLabel("Отправить").click();
  await expect(page.getByRole("alert")).toContainText("Агент занят");
  await page.route("**/api/sessions", (route) => route.abort());
  await page.getByLabel("Отправить").click();
  await expect(page.getByRole("alert")).toContainText("Нет связи");
  await snap(page, "backend-error");
  await expect(page.getByLabel("Задача")).toHaveValue(/mean/);
});

test("model catalog keyboard selection, cancel and scoped preferences", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.getByText("Настройки", { exact: true }).click();
  const model = page.getByRole("combobox", { name: "Основная модель" });
  await model.click();
  await expect(
    page.getByRole("option").filter({ hasText: "nemo-fast" }),
  ).toBeVisible();
  await snap(page, "model-picker");
  await model.press("ArrowDown");
  await model.press("Enter");
  await expect(model).toHaveValue("nemo-fast");
  const skills = page.getByRole("combobox", { name: "Модель навыков" });
  await skills.fill("nemo-think");
  await skills.press("Enter");
  await page.getByText("Применить").click();
  await page.reload();
  await expect(page.locator(".model")).toContainText("nemo-fast");
  await page.getByText("Настройки", { exact: true }).click();
  await expect(skills).toHaveValue("nemo-think");
  await page.locator("dialog").getByText("OpenRouter", { exact: true }).click();
  await expect(model).not.toHaveValue("nemo-fast");
  await model.click();
  await model.press("Escape");
  await expect(page.locator("dialog")).toBeVisible();
  await page.getByLabel("Закрыть", { exact: true }).click();
  await expect(page.locator(".model")).toContainText("nemo-fast");
  expect(errors).toEqual([]);
});

test("starters are editable drafts, never change permissions or submit", async ({
  page,
}) => {
  const switches = page.getByRole("switch");
  await switches.first().click();
  for (const button of await page.locator(".samples button").all()) {
    await button.click();
    await expect(page.getByLabel("Задача")).not.toHaveValue("");
    await expect(switches.first()).toHaveAttribute("aria-checked", "false");
    await expect(page.locator("article")).toHaveCount(0);
  }
  await page.getByLabel("Задача").fill("");
  await page.getByText("Настройки", { exact: true }).click();
  await expect(page.getByLabel("Доступ к проекту")).toHaveValue("execute");
  await snap(page, "project-settings");
  await page.getByText("Применить").click();
  await expect(page.locator(".location")).toContainText("с подтверждением");
});

test("cat animates at rest and respects reduced motion", async ({ page }) => {
  const frame = () =>
    page
      .locator(".scene")
      .evaluate((el) => (el as HTMLCanvasElement).toDataURL());
  // Track the bright star separately so a moving tail alone cannot pass.
  const star = () =>
    page.locator(".scene").evaluate((el) => {
      const ctx = (el as HTMLCanvasElement).getContext("2d")!;
      const { data } = ctx.getImageData(202, 32, 18, 19);
      return Array.from(data).filter((v, i) => i % 4 === 0 && v > 245).length;
    });
  const firstStar = await star();
  expect(firstStar).toBeGreaterThan(30);
  const first = await frame();
  await page.waitForTimeout(500);
  expect(await frame()).toBe(first);
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await expect.poll(frame, { timeout: 3500 }).not.toBe(first);
  await expect.poll(star).not.toBe(firstStar);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByLabel("Открыть меню").click();
  await page.getByText("Настройки", { exact: true }).click();
  await page.getByRole("combobox", { name: "Модель навыков" }).click();
  await expect(page.getByRole("listbox")).toBeInViewport();
  expect(await page.evaluate(() => document.body.scrollWidth)).toBe(390);
});

test("starter instructions match project access", async ({ page }) => {
  const draft = page.getByLabel("Задача");
  await page.getByText("Проверить код", { exact: true }).click();
  await expect(draft).toHaveValue(
    /Проведи ревью.*ничего не меняй[\s\S]*def mean/,
  );
  await page.getByText("Создать и проверить", { exact: true }).click();
  await expect(draft).toHaveValue(
    /test_limits.py.*Запусти pytest[\s\S]*def clamp/,
  );
  await page.getByText("Настройки", { exact: true }).click();
  await page.getByLabel("Доступ к проекту").selectOption("none");
  await page.getByText("Применить").click();
  await page.getByText("Написать тесты", { exact: true }).click();
  await expect(draft).toHaveValue(/тесты не запускай[\s\S]*def clamp/);
  expect(
    await draft.evaluate((el) => el.scrollHeight - el.clientHeight),
  ).toBeLessThanOrEqual(1);
  await expect(page.locator("article")).toHaveCount(0);
  await snap(page, "starter-tests");
});

test("provider catalog is shared by the composer and both model selectors", async ({
  page,
}) => {
  await page.route("**/api/models/aicrew", (route) =>
    route.fulfill({ json: ["provider-example", "nemo-fast"] }),
  );
  await page.getByText("Настройки", { exact: true }).click();
  await page.getByText("Обновить модели").click();
  await page.getByText("Моделей у провайдера · 2").waitFor();
  for (const name of ["Основная модель", "Модель навыков"]) {
    await page.getByRole("combobox", { name }).click();
    await page
      .getByRole("option")
      .filter({ hasText: "provider-example" })
      .click();
  }
  await page.getByText("Применить").click();
  await page.locator(".model").click();
  await expect(page.locator(".popup")).toContainText("provider-example");
});
