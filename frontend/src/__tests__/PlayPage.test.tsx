import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { PlayPage } from "../pages/PlayPage";
import { api, ApiError } from "../lib/api";

vi.mock("../lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../lib/api")>();
  return {
    ...actual,
    api: {
      createUser: vi.fn(),
      createSlate: vi.fn(),
      submitRanking: vi.fn(),
      progress: vi.fn(),
      catalogMap: vi.fn(),
      topPicks: vi.fn(),
      user: vi.fn(),
    },
  };
});

const slate = {
  recommendation_id: "rec-1",
  round: 1,
  items: [1, 2, 3, 4, 5].map((index) => ({
    product_id: `B00000000${index}`,
    position: index - 1,
    title: `Item ${index}`,
    clothing_type: "shirt",
    department: "Men",
    image_url: null,
  })),
};

beforeEach(() => {
  localStorage.clear();
  vi.mocked(api.createUser).mockResolvedValue({ user_id: "user-1" });
  vi.mocked(api.createSlate).mockResolvedValue(slate);
  vi.mocked(api.progress).mockResolvedValue({ user_id: "user-1", rounds: [] });
  vi.mocked(api.catalogMap).mockResolvedValue({ items: [] });
  vi.mocked(api.user).mockResolvedValue({ user_id: "user-1", round_count: 0, diagnostics: { preference_norm: 0, updated_at: null } });
  vi.mocked(api.topPicks).mockResolvedValue({
    current: slate.items.map(({ product_id, title, clothing_type, department, image_url }) => ({
      product_id,
      title,
      clothing_type,
      department,
      image_url,
    })),
    earlier: null,
  });
});

describe("PlayPage", () => {
  it("creates a user, loads the first slate, and stores the user id", async () => {
    render(<PlayPage />);

    expect((await screen.findAllByTestId("slate-card")).length).toBe(5);
    expect(localStorage.getItem("cc.user_id")).toBe("user-1");
    expect(screen.getByText("Round 1")).toBeInTheDocument();
  });

  it("submits the order as the user arranged it", async () => {
    vi.mocked(api.submitRanking).mockResolvedValue({
      round_count: 1,
      duplicate: false,
      next_slate: { ...slate, recommendation_id: "rec-2", round: 2 },
    });
    render(<PlayPage />);
    await screen.findAllByTestId("slate-card");

    fireEvent.click(screen.getByLabelText("move Item 1 down"));
    fireEvent.click(screen.getByRole("button", { name: "Confirm ranking" }));

    await waitFor(() =>
      expect(api.submitRanking).toHaveBeenCalledWith("rec-1", {
        user_id: "user-1",
        ranked_product_ids: ["B000000002", "B000000001", "B000000003", "B000000004", "B000000005"],
        next_slate: true,
      }),
    );
    expect(await screen.findByText("Round 2")).toBeInTheDocument();
  });

  it("reloads the next slate when the server reports a duplicate submit", async () => {
    vi.mocked(api.submitRanking).mockRejectedValue(new ApiError(409, "already submitted"));
    render(<PlayPage />);
    await screen.findAllByTestId("slate-card");

    fireEvent.click(screen.getByRole("button", { name: "Confirm ranking" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("already submitted");
    await waitFor(() => expect(api.createSlate).toHaveBeenCalledTimes(2));
  });
});

describe("PlayPage stale user", () => {
  it("creates a new user when the stored user is unknown to the server", async () => {
    localStorage.setItem("cc.user_id", "gone-user");
    vi.mocked(api.createSlate).mockRejectedValueOnce(new ApiError(404, "unknown user"));
    render(<PlayPage />);

    expect((await screen.findAllByTestId("slate-card")).length).toBe(5);
    expect(api.createUser).toHaveBeenCalledTimes(1);
    expect(localStorage.getItem("cc.user_id")).toBe("user-1");
  });
});
