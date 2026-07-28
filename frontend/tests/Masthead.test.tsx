import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, render, screen } from "@testing-library/react";
import { Masthead } from "../src/components/Masthead";

describe("Masthead", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-01-01T15:04:00Z"));
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("renders the brand and the current time", () => {
    render(<Masthead />);
    expect(screen.getByRole("heading", { name: "NYC Service Intake" })).toBeInTheDocument();
    const expected = new Date("2026-01-01T15:04:00Z").toLocaleTimeString("en-US", {
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
    });
    expect(screen.getByText(new RegExp(expected))).toBeInTheDocument();
  });

  it("updates the displayed time every 30 seconds", () => {
    render(<Masthead />);
    vi.setSystemTime(new Date("2026-01-01T15:05:00Z"));
    act(() => vi.advanceTimersByTime(30000));
    const expected = new Date("2026-01-01T15:05:00Z").toLocaleTimeString("en-US", {
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
    });
    expect(screen.getByText(new RegExp(expected))).toBeInTheDocument();
  });
});
