import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { act, fireEvent, render, screen } from "@testing-library/react";
import { vi } from "vitest";
import { ToastRegion, useToast } from "../src/components/Toast";

function Harness() {
  const { show, toasts } = useToast();
  return (
    <>
      <button onClick={() => show("Hello there")}>show-plain</button>
      <button onClick={() => show("Something failed", true)}>show-danger</button>
      <button onClick={() => show("Quick one", false, 50)}>show-quick</button>
      <ToastRegion toasts={toasts} />
    </>
  );
}

describe("Toast", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("renders a live region with no toasts initially", () => {
    render(<Harness />);
    expect(screen.getByRole("region", { name: "Notifications" })).toBeInTheDocument();
    expect(screen.queryByRole("status")).toBeNull();
  });

  it("shows a toast with the given text", () => {
    render(<Harness />);
    act(() => fireEvent.click(screen.getByText("show-plain")));
    expect(screen.getByRole("status")).toHaveTextContent("Hello there");
  });

  it("marks danger toasts with the toast--danger class", () => {
    render(<Harness />);
    act(() => fireEvent.click(screen.getByText("show-danger")));
    expect(screen.getByRole("status")).toHaveClass("toast--danger");
  });

  it("does not mark plain toasts as danger", () => {
    render(<Harness />);
    act(() => fireEvent.click(screen.getByText("show-plain")));
    expect(screen.getByRole("status")).not.toHaveClass("toast--danger");
  });

  it("auto-dismisses after the default 2600ms", () => {
    render(<Harness />);
    act(() => fireEvent.click(screen.getByText("show-plain")));
    expect(screen.getByRole("status")).toBeInTheDocument();
    act(() => vi.advanceTimersByTime(2599));
    expect(screen.getByRole("status")).toBeInTheDocument();
    act(() => vi.advanceTimersByTime(1));
    expect(screen.queryByRole("status")).toBeNull();
  });

  it("honors a custom dismiss delay", () => {
    render(<Harness />);
    act(() => fireEvent.click(screen.getByText("show-quick")));
    expect(screen.getByRole("status")).toBeInTheDocument();
    act(() => vi.advanceTimersByTime(50));
    expect(screen.queryByRole("status")).toBeNull();
  });

  it("stacks multiple toasts independently", () => {
    render(<Harness />);
    act(() => fireEvent.click(screen.getByText("show-plain")));
    act(() => fireEvent.click(screen.getByText("show-danger")));
    expect(screen.getAllByRole("status")).toHaveLength(2);
  });
});
