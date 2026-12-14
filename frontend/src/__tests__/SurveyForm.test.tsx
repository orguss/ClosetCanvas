import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { SurveyForm } from "../components/SurveyForm";

describe("SurveyForm", () => {
  it("submits the chosen score", () => {
    const onSubmit = vi.fn();
    render(<SurveyForm busy={false} onSubmit={onSubmit} />);

    fireEvent.click(screen.getByLabelText("4"));
    fireEvent.click(screen.getByRole("button", { name: "Submit and finish" }));

    expect(onSubmit).toHaveBeenCalledWith(4);
  });

  it("keeps submit disabled until a score is chosen", () => {
    render(<SurveyForm busy={false} onSubmit={vi.fn()} />);

    expect(screen.getByRole("button", { name: "Submit and finish" })).toBeDisabled();
  });

  it("skip finishes without a score", () => {
    const onSubmit = vi.fn();
    render(<SurveyForm busy={false} onSubmit={onSubmit} />);

    fireEvent.click(screen.getByRole("button", { name: "Skip and finish" }));

    expect(onSubmit).toHaveBeenCalledWith(null);
  });

  it("disables every control while busy", () => {
    render(<SurveyForm busy onSubmit={vi.fn()} />);

    expect(screen.getByRole("button", { name: "Skip and finish" })).toBeDisabled();
    expect(screen.getByLabelText("3")).toBeDisabled();
  });
});
