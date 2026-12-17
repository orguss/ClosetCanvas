import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { PlayPage } from "../pages/PlayPage";
import { ApiError, api } from "../lib/api";

vi.mock("../lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../lib/api")>();
  return {
    ...actual,
    api: {
      config: vi.fn(),
      createSession: vi.fn(),
      onboardingTemplate: vi.fn(),
      submitOnboarding: vi.fn(),
      session: vi.fn(),
      createSlate: vi.fn(),
      submitRanking: vi.fn(),
      picks: vi.fn(),
      stop: vi.fn(),
    },
  };
});

const product = (index: number) => ({
  product_id: `B00000000${index}`,
  position: index - 1,
  title: `Item ${index}`,
  clothing_type: "shirt",
  department: "Men",
  image_url: null,
});

const nine = Array.from({ length: 9 }, (_, index) => ({
  product_id: `T00000000${index}`,
  position: index,
  title: `Pick ${index}`,
  clothing_type: "dress",
  department: "Women",
  image_url: null,
}));

const slate = (round: number) => ({
  recommendation_id: `rec-${round}`,
  round,
  items: [1, 2, 3, 4, 5].map(product),
});

const ranked = (state: "active" | "settled" | "stopped", noChange = false) => ({
  state,
  no_change: noChange,
  round_count: 1,
  stop_reason: state === "stopped" ? "round_cap" : null,
  duplicate: false,
});

const idle = { consecutive_no_change: 0, stop_reason: null, department: null, onboarding_required: false };

beforeEach(() => {
  sessionStorage.clear();
  vi.clearAllMocks();
  vi.mocked(api.config).mockResolvedValue({
    sim_enabled: false,
    slate_size: 5,
    round_cap: 30,
    no_change_to_settle: 2,
  });
  vi.mocked(api.createSession).mockResolvedValue({ session_id: "s1", state: "active", round_count: 0 });
  vi.mocked(api.onboardingTemplate).mockResolvedValue({ items: nine });
  vi.mocked(api.submitOnboarding).mockResolvedValue({ onboarded: true });
  vi.mocked(api.createSlate).mockResolvedValue(slate(1));
  vi.mocked(api.picks).mockResolvedValue({ items: slate(1).items });
});

/** Answer the department question, then pick three of the nine, and wait for the first slate. */
async function startFresh(choice = "Men") {
  fireEvent.click(await screen.findByRole("button", { name: choice }));
  const cards = await screen.findAllByRole("button", { pressed: false });
  for (const card of cards.slice(0, 3)) fireEvent.click(card);
  fireEvent.click(screen.getByRole("button", { name: "Use these three" }));
  return screen.findAllByTestId("slate-card");
}

describe("PlayPage", () => {
  it("starts a session, shows the slate and stores only the session id", async () => {
    render(<PlayPage />);

    expect((await startFresh()).length).toBe(5);
    expect(sessionStorage.getItem("cc.session_id")).toBe("s1");
    expect(localStorage.length).toBe(0);
    expect(screen.getByText("Round 1 of 30")).toBeInTheDocument();
    expect(api.createSession).toHaveBeenCalledWith({ department: "Men", onboard: true });
  });

  it("asks the department question before any session exists", async () => {
    render(<PlayPage />);

    expect(await screen.findByText("Which section should we show you?")).toBeInTheDocument();
    expect(api.createSession).not.toHaveBeenCalled();
  });

  it("prefer not to say starts the session with no department filter", async () => {
    render(<PlayPage />);

    await startFresh("Prefer not to say");

    expect(api.createSession).toHaveBeenCalledWith({ department: null, onboard: true });
  });

  it("keeps the slate hidden until three products are picked", async () => {
    render(<PlayPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Women" }));
    const picker = await screen.findByRole("list", { name: "nine products, choose three" });
    const cards = within(picker).getAllByRole("button");
    fireEvent.click(cards[0]);
    fireEvent.click(cards[1]);

    expect(screen.getByRole("button", { name: "Use these three" })).toBeDisabled();
    fireEvent.click(cards[2]);
    expect(screen.getByRole("button", { name: "Use these three" })).toBeEnabled();
    fireEvent.click(cards[3]);
    expect(cards[3]).toBeDisabled();
  });

  it("states that data is deleted on Stop or server stop", async () => {
    render(<PlayPage />);

    await startFresh();
    expect(await screen.findByText(/Stop deletes them, and so does stopping the local server/)).toBeInTheDocument();
  });

  it("submits the order as the user arranged it", async () => {
    vi.mocked(api.submitRanking).mockResolvedValue(ranked("active"));
    render(<PlayPage />);
    await startFresh();

    fireEvent.click(screen.getByLabelText("move Item 1 down"));
    fireEvent.click(screen.getByRole("button", { name: "Confirm ranking" }));

    await waitFor(() =>
      expect(api.submitRanking).toHaveBeenCalledWith("s1", "rec-1", [
        "B000000002",
        "B000000001",
        "B000000003",
        "B000000004",
        "B000000005",
      ]),
    );
  });

  it("shows the settled banner with Keep ranking and Stop after two no-change slates", async () => {
    vi.mocked(api.submitRanking).mockResolvedValue(ranked("settled", true));
    vi.mocked(api.createSlate).mockResolvedValueOnce(slate(1)).mockResolvedValueOnce(slate(2));
    render(<PlayPage />);
    await startFresh();

    fireEvent.click(screen.getByRole("button", { name: "Confirm ranking" }));

    expect(await screen.findByRole("button", { name: "Keep ranking" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Keep ranking" }));
    await waitFor(() => expect(screen.queryByRole("button", { name: "Keep ranking" })).toBeNull());
  });

  it("Stop shows picks and the survey, then deletes the session", async () => {
    vi.mocked(api.stop).mockResolvedValue({ state: "stopped" });
    render(<PlayPage />);
    await startFresh();

    fireEvent.click(screen.getByRole("button", { name: "Stop" }));
    expect(await screen.findByText("How well do these 5 match your taste?")).toBeInTheDocument();

    fireEvent.click(screen.getByLabelText("5"));
    fireEvent.click(screen.getByRole("button", { name: "Submit and finish" }));

    await waitFor(() => expect(api.stop).toHaveBeenCalledWith("s1", 5));
    expect(sessionStorage.getItem("cc.session_id")).toBeNull();
    expect(await screen.findByText("Session ended")).toBeInTheDocument();
  });

  it("a round-cap stop goes straight to picks and the survey", async () => {
    vi.mocked(api.submitRanking).mockResolvedValue(ranked("stopped"));
    render(<PlayPage />);
    await startFresh();

    fireEvent.click(screen.getByRole("button", { name: "Confirm ranking" }));

    expect(await screen.findByText("How well do these 5 match your taste?")).toBeInTheDocument();
  });

  it("a stored session the server forgot asks the department question again with a notice", async () => {
    sessionStorage.setItem("cc.session_id", "gone");
    vi.mocked(api.session).mockRejectedValue(new ApiError(404, "unknown session"));
    render(<PlayPage />);

    expect(await screen.findByText(/local server restarted/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Men" })).toBeInTheDocument();
    expect(sessionStorage.getItem("cc.session_id")).toBeNull();
  });

  it("a stored session still waiting for onboarding resumes at the picker", async () => {
    sessionStorage.setItem("cc.session_id", "s1");
    vi.mocked(api.session).mockResolvedValue({
      session_id: "s1",
      state: "active",
      round_count: 0,
      ...idle,
      onboarding_required: true,
      pending_slate: null,
    });
    render(<PlayPage />);

    expect(await screen.findByText("Pick three you like")).toBeInTheDocument();
    expect(api.createSession).not.toHaveBeenCalled();
  });

  it("resumes a pending slate instead of creating a new one", async () => {
    sessionStorage.setItem("cc.session_id", "s1");
    vi.mocked(api.session).mockResolvedValue({
      session_id: "s1",
      state: "active",
      round_count: 3,
      ...idle,
      pending_slate: slate(4),
    });
    render(<PlayPage />);

    expect(await screen.findByText("Round 4 of 30")).toBeInTheDocument();
    expect(api.createSlate).not.toHaveBeenCalled();
  });
});
