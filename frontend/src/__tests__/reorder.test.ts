import { describe, expect, it } from "vitest";
import { moveItem } from "../lib/reorder";

describe("moveItem", () => {
  it("moves an item forward and backward without mutating the input", () => {
    const items = ["a", "b", "c", "d"];

    expect(moveItem(items, 0, 2)).toEqual(["b", "c", "a", "d"]);
    expect(moveItem(items, 3, 1)).toEqual(["a", "d", "b", "c"]);
    expect(items).toEqual(["a", "b", "c", "d"]);
  });

  it("rejects out-of-range indices", () => {
    expect(() => moveItem(["a", "b"], 0, 2)).toThrow(RangeError);
    expect(() => moveItem(["a", "b"], -1, 0)).toThrow(RangeError);
  });
});
