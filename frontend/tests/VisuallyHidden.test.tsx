import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { VisuallyHidden } from "../src/components/VisuallyHidden";

describe("VisuallyHidden", () => {
  it("renders its children inside a visually-hidden span", () => {
    render(<VisuallyHidden>Screen-reader only text</VisuallyHidden>);
    const el = screen.getByText("Screen-reader only text");
    expect(el.tagName).toBe("SPAN");
    expect(el).toHaveClass("sr-only");
  });
});
