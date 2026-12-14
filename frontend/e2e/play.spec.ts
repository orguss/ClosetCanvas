import { expect, test, type Route } from "@playwright/test";

const product = (index: number) => ({
  product_id: `B00000000${index}`,
  position: index - 1,
  title: `Item ${index}`,
  clothing_type: "shirt",
  department: "Men",
  image_url: null,
});

const slate = (round: number) => ({
  recommendation_id: `rec-${round}`,
  round,
  items: [1, 2, 3, 4, 5].map(product),
});

// Mocked backend: the spec exercises the UI contract, not the model.
test.beforeEach(async ({ page }) => {
  let submissions = 0;
  await page.route("**/api/v1/users", (route: Route) =>
    route.fulfill({ status: 201, json: { user_id: "user-1" } }),
  );
  await page.route("**/api/v1/users/user-1/slates", (route: Route) =>
    route.fulfill({ status: 201, json: slate(1) }),
  );
  await page.route("**/api/v1/users/user-1/progress", (route: Route) =>
    route.fulfill({ json: { user_id: "user-1", rounds: [] } }),
  );
  await page.route("**/api/v1/users/user-1", (route: Route) =>
    route.fulfill({
      json: { user_id: "user-1", round_count: 0, diagnostics: { preference_norm: 0, updated_at: null } },
    }),
  );
  await page.route("**/api/v1/users/user-1/top-picks", (route: Route) =>
    route.fulfill({ json: { current: [1, 2, 3, 4, 5].map(product), earlier: null } }),
  );
  await page.route("**/api/v1/catalog/map", (route: Route) =>
    route.fulfill({ json: { items: [] } }),
  );
  await page.route("**/api/v1/slates/*/ranking", (route: Route) => {
    submissions += 1;
    if (submissions > 1) {
      return route.fulfill({ status: 409, json: { detail: "already submitted" } });
    }
    return route.fulfill({
      json: { round_count: 1, duplicate: false, next_slate: slate(2) },
    });
  });
});

test("ranks a slate, submits once, and rejects a duplicate submit", async ({ page }) => {
  await page.goto("/#/play");
  await expect(page.getByLabel("move Item 1 down")).toBeVisible();

  await page.getByLabel("move Item 1 down").click();
  await page.getByRole("button", { name: "Confirm ranking" }).click();
  await expect(page.getByText("Round 2")).toBeVisible();

  await page.getByRole("button", { name: "Confirm ranking" }).click();
  await expect(page.getByRole("alert")).toContainText("already submitted");
});

test("dragging a card reorders the slate", async ({ page }) => {
  await page.goto("/#/play");
  await expect(page.getByLabel("move Item 1 down")).toBeVisible();

  const first = page.getByTestId("slate-card").first();
  const second = page.getByTestId("slate-card").nth(1);
  const from = await first.boundingBox();
  const to = await second.boundingBox();
  if (!from || !to) throw new Error("slate cards have no layout box");

  await page.mouse.move(from.x + from.width / 2, from.y + from.height / 2);
  await page.mouse.down();
  await page.mouse.move(from.x + from.width / 2, from.y + from.height / 2 + 10, { steps: 5 });
  await page.mouse.move(to.x + to.width / 2, to.y + to.height / 2 + 10, { steps: 20 });
  await page.mouse.up();

  // Item 1 was first; after the drag it should sit at rank 2.
  await expect(page.getByTestId("slate-card").nth(1)).toContainText("Item 1");
  await expect(page.getByTestId("slate-card").first()).toContainText("Item 2");
});
