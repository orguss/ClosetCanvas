import { expect, test } from "@playwright/test";

// Runs against the real API (see playwright.config.ts), not mocks.

/** Answer the section question, pick three of the nine products, and wait for the first slate. */
async function startSession(page: import("@playwright/test").Page) {
  await page.goto("/#/play");
  await page.getByRole("button", { name: "Prefer not to say" }).click();
  const picker = page.getByRole("list", { name: "nine products, choose three" });
  await expect(picker.getByRole("button")).toHaveCount(9);
  for (const card of await picker.getByRole("button").all()) {
    if ((await picker.getByRole("button", { pressed: true }).count()) === 3) break;
    await card.click();
  }
  await page.getByRole("button", { name: "Use these three" }).click();
  await expect(page.getByTestId("slate-card")).toHaveCount(5);
}

async function confirmUnchanged(page: import("@playwright/test").Page) {
  await expect(page.getByTestId("slate-card")).toHaveCount(5);
  await page.getByRole("button", { name: "Confirm ranking" }).click();
}

test("two unchanged slates settle the session; Stop keeps it until the user deletes it", async ({ page, request }) => {
  await startSession(page);

  const sessionId = await page.evaluate(() => sessionStorage.getItem("cc.session_id"));
  expect(sessionId).toMatch(/^[0-9a-f]{32}$/);

  await confirmUnchanged(page);
  await expect(page.getByText("Round 2 of 30")).toBeVisible();
  await confirmUnchanged(page);

  await expect(page.getByRole("button", { name: "Keep ranking" })).toBeVisible();
  await page.getByRole("button", { name: "Keep ranking" }).click();
  await expect(page.getByRole("button", { name: "Keep ranking" })).toHaveCount(0);

  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await expect(page.getByText("How well do these 5 match your taste?")).toBeVisible();
  await page.getByLabel("4").check();
  await page.getByRole("button", { name: "Submit and finish" }).click();
  await expect(page.getByRole("heading", { name: "Session ended" })).toBeVisible();

  expect(await page.evaluate(() => sessionStorage.getItem("cc.session_id"))).toBeNull();
  const kept = await request.get(`/api/v1/sessions/${sessionId}`);
  expect((await kept.json()).state).toBe("stopped");

  await page.getByRole("button", { name: "Delete my rankings" }).click();
  await expect(page.getByText("Your rankings were deleted.")).toBeVisible();
  const gone = await request.get(`/api/v1/sessions/${sessionId}`);
  expect(gone.status()).toBe(404);
});

test("a changed ranking does not settle the session", async ({ page }) => {
  await startSession(page);

  await page.getByRole("button", { name: /^move .* down$/ }).first().click();
  await page.getByRole("button", { name: "Confirm ranking" }).click();

  await expect(page.getByText("Round 2 of 30")).toBeVisible();
  await expect(page.getByRole("button", { name: "Keep ranking" })).toHaveCount(0);
});
