import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { DescribeField } from "../src/components/DescribeField";
import type { SearchHit } from "../src/api";

const hits: SearchHit[] = [
  {
    ka_number: "KA-100",
    title: "Noise Complaint",
    category: "Noise",
    subcategories: ["Loud Music"],
    agency: "NYPD",
    distance: 0.1,
    rank: 1,
  },
  {
    ka_number: "KA-200",
    title: "Heat Complaint",
    category: "Housing",
    subcategories: ["Heat/Hot Water"],
    agency: "HPD",
    distance: 0.3,
    rank: 2,
  },
];

function Harness({
  hits,
  loading = false,
  onPick = () => {},
  onQuery = () => {},
}: {
  hits: SearchHit[];
  loading?: boolean;
  onPick?: (h: SearchHit) => void;
  onQuery?: (q: string) => void;
}) {
  const [value, setValue] = useState("");
  return (
    <MemoryRouter>
      <DescribeField
        value={value}
        onChange={setValue}
        onQuery={onQuery}
        hits={hits}
        loading={loading}
        onPick={onPick}
        hint="Try naming a place, a building type, or a city agency you've heard of."
      />
    </MemoryRouter>
  );
}

describe("DescribeField", () => {
  it("renders the hint text", () => {
    render(<Harness hits={[]} />);
    expect(screen.getByText(/Try naming a place/)).toBeInTheDocument();
  });

  it("does not query until at least 2 non-whitespace characters are entered", async () => {
    const user = userEvent.setup();
    const onQuery = vi.fn();
    render(<Harness hits={[]} onQuery={onQuery} />);
    await user.type(screen.getByRole("combobox"), "a");
    expect(onQuery).not.toHaveBeenCalled();
  });

  it("calls onQuery with the trimmed value once 2+ characters are entered", async () => {
    const user = userEvent.setup();
    const onQuery = vi.fn();
    render(<Harness hits={[]} onQuery={onQuery} />);
    await user.type(screen.getByRole("combobox"), "no");
    expect(onQuery).toHaveBeenCalledWith("no");
  });

  it("shows the loading message while searching", async () => {
    const user = userEvent.setup();
    render(<Harness hits={[]} loading />);
    await user.type(screen.getByRole("combobox"), "no");
    expect(screen.getByText("Searching the knowledge base…")).toBeInTheDocument();
  });

  it("renders a suggestion per hit once results arrive", async () => {
    const user = userEvent.setup();
    const { rerender } = render(<Harness hits={[]} />);
    await user.type(screen.getByRole("combobox"), "no");
    rerender(<Harness hits={hits} />);
    expect(screen.getByRole("listbox", { name: "Suggested articles" })).toBeInTheDocument();
    expect(screen.getAllByRole("option")).toHaveLength(2);
    expect(screen.getByText("Noise Complaint")).toBeInTheDocument();
  });

  it("closes the listbox once the text drops back below 2 characters", async () => {
    const user = userEvent.setup();
    const { rerender } = render(<Harness hits={[]} />);
    const box = screen.getByRole("combobox");
    await user.type(box, "no");
    rerender(<Harness hits={hits} />);
    expect(screen.getAllByRole("option")).toHaveLength(2);
    await user.clear(box);
    expect(screen.queryByRole("option")).toBeNull();
  });

  it("moves the active option with ArrowDown/ArrowUp and wraps around", async () => {
    const user = userEvent.setup();
    const { rerender } = render(<Harness hits={[]} />);
    const box = screen.getByRole("combobox");
    await user.type(box, "no");
    rerender(<Harness hits={hits} />);

    fireEvent.keyDown(box, { key: "ArrowDown" });
    let options = screen.getAllByRole("option");
    expect(options[0]).toHaveAttribute("aria-selected", "true");

    fireEvent.keyDown(box, { key: "ArrowDown" });
    options = screen.getAllByRole("option");
    expect(options[1]).toHaveAttribute("aria-selected", "true");

    // Wraps back to the first option.
    fireEvent.keyDown(box, { key: "ArrowDown" });
    options = screen.getAllByRole("option");
    expect(options[0]).toHaveAttribute("aria-selected", "true");

    // ArrowUp from index 0 wraps to the last option.
    fireEvent.keyDown(box, { key: "ArrowUp" });
    options = screen.getAllByRole("option");
    expect(options[1]).toHaveAttribute("aria-selected", "true");
  });

  it("picks the first hit on Enter when nothing has been arrowed to yet", async () => {
    const user = userEvent.setup();
    const onPick = vi.fn();
    const { rerender } = render(<Harness hits={[]} onPick={onPick} />);
    const box = screen.getByRole("combobox");
    await user.type(box, "no");
    rerender(<Harness hits={hits} onPick={onPick} />);

    fireEvent.keyDown(box, { key: "Enter" });
    expect(onPick).toHaveBeenCalledWith(hits[0]);
    expect(screen.queryByRole("option")).toBeNull();
  });

  it("picks the arrowed-to hit on Enter", async () => {
    const user = userEvent.setup();
    const onPick = vi.fn();
    const { rerender } = render(<Harness hits={[]} onPick={onPick} />);
    const box = screen.getByRole("combobox");
    await user.type(box, "no");
    rerender(<Harness hits={hits} onPick={onPick} />);

    fireEvent.keyDown(box, { key: "ArrowDown" });
    fireEvent.keyDown(box, { key: "ArrowDown" });
    fireEvent.keyDown(box, { key: "Enter" });
    expect(onPick).toHaveBeenCalledWith(hits[1]);
  });

  it("closes the listbox on Escape without picking anything", async () => {
    const user = userEvent.setup();
    const onPick = vi.fn();
    const { rerender } = render(<Harness hits={[]} onPick={onPick} />);
    const box = screen.getByRole("combobox");
    await user.type(box, "no");
    rerender(<Harness hits={hits} onPick={onPick} />);

    fireEvent.keyDown(box, { key: "Escape" });
    expect(screen.queryByRole("option")).toBeNull();
    expect(onPick).not.toHaveBeenCalled();
  });

  it("picks a hit when it is clicked", async () => {
    const user = userEvent.setup();
    const onPick = vi.fn();
    const { rerender } = render(<Harness hits={[]} onPick={onPick} />);
    const box = screen.getByRole("combobox");
    await user.type(box, "no");
    rerender(<Harness hits={hits} onPick={onPick} />);

    await user.click(screen.getByText("Heat Complaint"));
    expect(onPick).toHaveBeenCalledWith(hits[1]);
    expect(screen.queryByRole("option")).toBeNull();
  });
});
