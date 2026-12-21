import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { SortableSlate } from "../components/SortableSlate";
import type { SlateItem } from "../lib/api";

const items: SlateItem[] = [1, 2, 3, 4, 5].map((index) => ({
  product_id: `B00000000${index}`,
  position: index - 1,
  title: `Item ${index}`,
  clothing_type: "shirt",
  department: "Men",
  image_url: null,
}));

describe("SortableSlate", () => {
  it("renders five cards with rank badges 1 to 5", () => {
    render(<SortableSlate items={items} disabled={false} onMove={() => {}} />);

    expect(screen.getAllByTestId("slate-card")).toHaveLength(5);
    expect(screen.getByLabelText("rank 1")).toHaveTextContent("1");
    expect(screen.getByLabelText("rank 5")).toHaveTextContent("5");
  });

  it("moves an item down with its button", () => {
    const onMove = vi.fn();
    render(<SortableSlate items={items} disabled={false} onMove={onMove} />);

    fireEvent.click(screen.getByLabelText("move Item 1 down"));

    expect(onMove).toHaveBeenCalledWith(0, 1);
  });

  it("disables the up button on the first card and down on the last", () => {
    render(<SortableSlate items={items} disabled={false} onMove={() => {}} />);

    expect(screen.getByLabelText("move Item 1 up")).toBeDisabled();
    expect(screen.getByLabelText("move Item 5 down")).toBeDisabled();
  });

  it("disables every control while busy", () => {
    render(<SortableSlate items={items} disabled onMove={() => {}} />);

    expect(screen.getByLabelText("move Item 2 down")).toBeDisabled();
  });
});
