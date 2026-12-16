// Opt-in. Use only a fresh local server with a disposable --runtime-root.
import { chromium } from "@playwright/test";
import assert from "node:assert/strict";
import { writeFileSync, mkdtempSync } from "node:fs";
const url = process.env.LIVE_WORKSPACE_URL;
assert.match(url || "", /^http:\/\/127\.0\.0\.1:\d+$/);
const dir = mkdtempSync("/tmp/browser-audit-");
console.log(dir);
const browser = await chromium.launch({ channel: "chrome" });
const tasks = {
  V: "Создай test_clock.py с from types import SimpleNamespace и функцией test_clock(), в которой две строки: clock = SimpleNamespace() и assert clock.time + 1 == 2. Сначала запусти этот тест без изменений, он должен упасть. Затем исправь начальные данные в созданном тобой тесте через fix_source, сохрани проверку и запусти pytest повторно.",
  T: "Проверь точку входа кликера. Сохрани архитектуру и существующие файлы. Добавь корневой main.py, который реально запускает интерактивный кликер с сохранением, при EOF штатно выходит без записи. Проверь запуск main.py через run_program и повтори pytest.",
  R: "Создай в этой папке модуль calc.py с функцией add(a,b) для целых чисел. Сохрани файл test_calc.py с двумя проверками pytest для 2+3 и -1+1. Запусти pytest. Ответь кратко.",
  C: "Напиши многофайловый кликкер",
  D: "Создай многофайловый Python-кликер с отдельными модулями логики, интерфейса и сохранения прогресса. Самостоятельно выбери технические детали. Создай файлы в текущей рабочей директории, напиши тесты бизнес-логики, запусти их и исправь найденные проблемы. Не задавай необязательных уточняющих вопросов",
  A: "Привет",
  M: "Создай два отдельных файла a.md и b.md с заголовками A и B. Сначала a.md.",
  Q: "Создай файл stop.md с текстом stop.",
};
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 940 },
  });
  page.on("pageerror", (err) => console.error(err.message));
  await page.goto(url);
  const info = await (await page.request.get(url + "/api/info")).json();
  assert.ok(info.root.startsWith("/tmp/"));
  await page.getByText("Сервер подключён", { exact: true }).waitFor();
  const snap = (name) => page.screenshot({ path: dir + "/" + name + ".png" });
  for (const key of process.argv.slice(2)) {
    await page.keyboard.press("Control+k");
    await page.getByText("Настройки", { exact: true }).click();
    const model = page.getByRole("combobox", { name: "Основная модель" });
    await model.fill("nemo-fast");
    await model.press("Enter");
    await page.getByLabel("Доступ к проекту").selectOption("execute");
    const project =
      key === "T"
        ? process.env.AUDIT_PROJECT
        : "live-" + key + "-" + Date.now();
    if (key === "T") {
      assert.match(project, /^live-D-\d+$/);
      await page.getByText("Открыть проект", { exact: true }).click();
      await page.getByPlaceholder("Имя папки").fill(project);
    } else await page.getByPlaceholder("Автоматическое имя").fill(project);
    if (key === "R") {
      const response = page.waitForResponse((r) =>
        r.url().endsWith("models/aicrew"),
      );
      await page.getByText("Обновить модели").click();
      const res = await response;
      console.log(
        "catalog",
        res.status(),
        res.ok() ? (await res.json()).length : 0,
      );
      await snap("settings");
    }
    await page.getByText("Применить").click();
    await page.getByLabel("Задача").fill(tasks[key]);
    await page.getByLabel("Отправить").click();
    const stop = page.getByLabel("Остановить");
    await stop.waitFor();
    const deadline = Date.now() + 540000;
    let n = 0;
    while ((await stop.isVisible()) && Date.now() < deadline) {
      const approval = page.locator(".approval");
      if (await approval.isVisible()) {
        const msg = await approval.innerText();
        console.log(key, msg.split("\n").filter(Boolean).slice(0, 2));
        if (!n) await snap(key + "-permission");
        if (key === "Q") {
          await stop.click();
          await stop.waitFor({ state: "hidden", timeout: 60000 });
          break;
        }
        if (key === "M" && !n) await approval.getByText("Отклонить").click();
        else if (msg.includes("write_file") && key !== "M")
          await approval.getByText(/Разрешить write_file/).click();
        else await approval.getByText("Разрешить", { exact: true }).click();
        n++;
        await page.waitForFunction(
          (prev) => document.querySelector(".approval")?.innerText !== prev,
          msg,
        );
      }
      await page.waitForTimeout(180);
    }
    await snap(key + "-final");
    const sessions = await (
      await page.request.get(url + "/api/sessions")
    ).json();
    const session = sessions.find((s) => s.settings.project === project);
    writeFileSync(dir + "/" + key + ".json", JSON.stringify(session));
    const run = session.runs[0];
    console.log(
      key,
      project,
      run.status,
      run.ms,
      run.error,
      run.events
        .filter((e) => e.kind !== "llm_client")
        .map((e) => [
          e.name,
          e.data.path,
          e.data.exit_code,
          e.data.tests?.passed,
        ]),
    );
    assert.equal(session.settings.model, "nemo-fast");
    if (key === "Q") {
      assert.equal(run.status, "cancelled");
      assert.equal(run.events.at(-1).data.outcome, "cancelled");
      assert.equal(run.events.at(-1).status, "error");
    }
    if (key === "R") {
      await page.locator(".accessPanel summary").click();
      await page.getByText("Только чтение", { exact: true }).click();
      await page.locator(".location").filter({ hasText: "чтение" }).waitFor();
      await page.reload();
      await page.locator(".location").filter({ hasText: project }).waitFor();
    }
  }
} finally {
  await browser.close();
}
