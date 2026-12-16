// Opt-in real runs. Use a fresh loopback server and a disposable --runtime-root.
import { chromium } from "@playwright/test";
import assert from "node:assert/strict";
const url = process.env.LIVE_WORKSPACE_URL;
if (!url || !/^http:\/\/127\.0\.0\.1:\d+$/.test(url))
  throw Error("Set LIVE_WORKSPACE_URL to a fresh loopback server");
const b = await chromium.launch({ channel: "chrome" });
try {
  const p = await b.newPage({ viewport: { width: 1440, height: 900 } });
  const errors = [];
  p.on("pageerror", (error) => errors.push(error.message));
  await p.goto(url);
  await p.getByText("Сервер подключён", { exact: true }).waitFor();
  const snap = async (name) =>
    p.screenshot({
      path: "/tmp/v2shots/" + name + ".png",
      animations: "disabled",
    });
  async function settings() {
    await p.getByText("Настройки", { exact: true }).click();
    const primary = p.getByRole("combobox", { name: "Основная модель" });
    await primary.fill("nemo-fast");
    await primary.press("Enter");
  }
  const apply = () => p.getByText("Применить").click();
  async function send(text) {
    await p.getByLabel("Задача").fill(text);
    await p.getByLabel("Отправить").click();
    await p.getByLabel("Остановить").waitFor();
  }
  const done = async () => {
    await p
      .getByLabel("Остановить")
      .waitFor({ state: "hidden", timeout: 140000 });
    await p.locator(".prose").last().waitFor();
    await p.waitForTimeout(300);
  };
  await settings();
  await apply();
  await send("Что такое FFT? Ответь в двух предложениях.");
  await done();
  assert.equal(await p.locator(".inspector").count(), 0);
  await snap("chat");
  console.log("chat OK");
  await p.keyboard.press("Control+k");
  await settings();
  await p.getByLabel("Доступ к проекту").selectOption("execute");
  await apply();
  await send(
    "Создай в этой папке модуль calc.py с функцией add(a,b) для целых чисел. Сохрани файл test_calc.py с двумя проверками pytest для 2+3 и -1+1. Запусти pytest. Ответь кратко.",
  );
  await snap("active");
  for (let i = 0; i < 3; i++) {
    const a = p.locator(".approval");
    await a.waitFor({ timeout: 90000 });
    const msg = await a.innerText();
    console.log(msg.slice(0, 100));
    assert.match(msg, /write_file · (?:test_)?calc\.py|run_tests · pytest/);
    if (i === 0) await snap("permission");
    await a.getByText("Разрешить", { exact: true }).click();
    await p.waitForFunction(
      (prev) => document.querySelector(".approval")?.innerText !== prev,
      msg,
    );
  }
  await done();
  await p
    .locator(".timeline summary")
    .filter({ hasText: "run_tests" })
    .first()
    .click();
  await p.getByText(/Пройдено 2 из 2/).waitFor();
  await p.waitForTimeout(250);
  await snap("verified");
  console.log("pytest 2/2", errors);
  assert.equal(errors.length, 0);
} finally {
  await b.close();
}
