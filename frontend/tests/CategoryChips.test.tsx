import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { CategoryChips } from "../src/components/CategoryChips";
import type { Category } from "../src/api";

const categories: Category[] = [
  { category: "Noise", subcategories: ["Loud Music"], article_count: 12 },
  { category: "Housing", subcategories: ["Heat/Hot Water"], article_count: 34 },
];

describe("CategoryChips", () => {
  it("renders one chip per category with its article count", () => {
    render(<CategoryChips categories={categories} active="" onSelect={vi.fn()} />);
    expect(screen.getByRole("button", { name: /Noise/ })).toHaveTextContent("12");
    expect(screen.getByRole("button", { name: /Housing/ })).toHaveTextContent("34");
  });

  it("marks the active category as pressed", () => {
    render(<CategoryChips categories={categories} active="Housing" onSelect={vi.fn()} />);
    expect(screen.getByRole("button", { name: /Noise/ })).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByRole("button", { name: /Housing/ })).toHaveAttribute("aria-pressed", "true");
  });

  it("selects a category when its chip is clicked", async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();
    render(<CategoryChips categories={categories} active="" onSelect={onSelect} />);
    await user.click(screen.getByRole("button", { name: /Noise/ }));
    expect(onSelect).toHaveBeenCalledWith("Noise");
  });

  it("deselects (calls onSelect with an empty string) when the active chip is clicked again", async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();
    render(<CategoryChips categories={categories} active="Noise" onSelect={onSelect} />);
    await user.click(screen.getByRole("button", { name: /Noise/ }));
    expect(onSelect).toHaveBeenCalledWith("");
  });
});
