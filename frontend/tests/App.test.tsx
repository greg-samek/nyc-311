import { describe, expect, it } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import App from "../src/App";

function renderAt(path: string) {
  window.history.pushState({}, "", path);
  return render(<App />);
}

describe("App routing", () => {
  it("renders Home at /", async () => {
    renderAt("/");
    await waitFor(() => expect(screen.getByText(/Tell us what's wrong on your/)).toBeInTheDocument());
  });

  it("renders ArticleDetail at /articles/:ka", async () => {
    renderAt("/articles/KA-100");
    await waitFor(() => expect(screen.getByText("Noise Complaint")).toBeInTheDocument());
  });

  it("renders TicketDetail at /tickets/:ticketNumber", async () => {
    renderAt("/tickets/SR-1001");
    await waitFor(() => expect(screen.getByText("Service Ticket SR-1001")).toBeInTheDocument());
  });

  it("renders NotFound for an unknown path", () => {
    renderAt("/this-page-does-not-exist");
    expect(screen.getByText("That page isn't in the system.")).toBeInTheDocument();
  });
});
