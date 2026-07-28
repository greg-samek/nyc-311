import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";
import { Seal } from "../src/components/Seal";

describe("Seal", () => {
  it("renders the 311 mark, hidden from assistive tech", () => {
    const { container } = render(<Seal />);
    const el = container.querySelector(".seal");
    expect(el).not.toBeNull();
    expect(el).toHaveTextContent("311");
    expect(el).toHaveAttribute("aria-hidden", "true");
  });
});
