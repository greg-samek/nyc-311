import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Docket } from "../src/components/Docket";
import type { Stage } from "../src/components/Docket";

const baseProps = {
  borough: "",
  category: "",
  agency: "",
  kaNumber: "",
  ticketNumber: "",
  stage: "intake" as Stage,
  filed: false,
  filedAt: "",
  canFile: false,
  onFile: vi.fn(),
  onClear: vi.fn(),
};

describe("Docket", () => {
  it("shows 'not set' for unset borough/category and DRAFT in the header when not filed", () => {
    render(<Docket {...baseProps} />);
    expect(screen.getAllByText("not set")).toHaveLength(2); // borough + category
    expect(screen.getAllByText("DRAFT")).toHaveLength(2); // header stamp + status stamp
    expect(screen.getByText("resident")).toBeInTheDocument(); // "Filed by" is a fixed value, never empty
  });

  it("falls back to an em dash for rows with no custom empty label", () => {
    render(<Docket {...baseProps} />);
    // Routed to / Article / Filed rows have no `empty` prop -> em dash.
    expect(screen.getAllByText("—")).toHaveLength(3);
  });

  it("renders live values once the docket is filled in", () => {
    render(
      <Docket
        {...baseProps}
        borough="Brooklyn"
        category="Noise"
        agency="NYPD"
        kaNumber="KA-100"
        stage="routed"
        canFile
      />,
    );
    expect(screen.getByText("Brooklyn")).toBeInTheDocument();
    expect(screen.getByText("Noise")).toBeInTheDocument();
    expect(screen.getByText("NYPD")).toBeInTheDocument();
    expect(screen.getByText("KA-100")).toBeInTheDocument();
    expect(document.querySelector(".stage")).toHaveTextContent("Routed");
  });

  it("shows the ticket number and 'Filed' stamp once filed", () => {
    render(
      <Docket
        {...baseProps}
        filed
        stage="filed"
        ticketNumber="SR-1001"
        filedAt="Jan 1, 12:00 PM"
        agency="NYPD"
      />,
    );
    expect(screen.getByText("SR-1001")).toBeInTheDocument();
    expect(document.querySelector(".stage")).toHaveTextContent("Filed");
    expect(screen.getByText("FILED")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Filed ✓" })).toBeDisabled();
  });

  it("disables the File ticket button when canFile is false", () => {
    render(<Docket {...baseProps} canFile={false} />);
    expect(screen.getByRole("button", { name: "File ticket" })).toBeDisabled();
  });

  it("enables and wires up the File ticket button when canFile is true", async () => {
    const user = userEvent.setup();
    const onFile = vi.fn();
    render(<Docket {...baseProps} canFile onFile={onFile} />);
    const btn = screen.getByRole("button", { name: "File ticket" });
    expect(btn).toBeEnabled();
    await user.click(btn);
    expect(onFile).toHaveBeenCalledTimes(1);
  });

  it("wires up the Clear draft button regardless of canFile", async () => {
    const user = userEvent.setup();
    const onClear = vi.fn();
    render(<Docket {...baseProps} onClear={onClear} />);
    await user.click(screen.getByRole("button", { name: "Clear draft" }));
    expect(onClear).toHaveBeenCalledTimes(1);
  });
});
