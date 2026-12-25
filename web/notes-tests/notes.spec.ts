import { test, expect } from "@playwright/test";
import { readFile } from "node:fs/promises";

test("Ссылка и опора → подтверждения → TeX и PDF", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("Сервер подключён")).toBeVisible();
  await page.getByRole("button", { name: "Конспект", exact: true }).click();
  await page.getByLabel("Источник").fill("https://example.org");
  await page.getByLabel("Опора (необязательно)").fill("https://example.org");
  await page.getByLabel("Отправить").click();
  for (const action of ["notes_main", "notes_reference", "save_notes"]) {
    await expect(page.locator(".approval")).toContainText(action);
    await page.getByRole("button", { name: "Разрешить", exact: true }).click();
  }
  for (const ext of ["TeX", "PDF"]) {
    const download = page.waitForEvent("download");
    await page.getByText("Скачать " + ext, { exact: true }).click();
    const file = await download;
    expect(file.suggestedFilename()).toBe("notes." + ext.toLowerCase());
    expect((await readFile(await file.path())).toString()).toContain(ext === "PDF" ? "%PDF" : "Факт");
  }
});
