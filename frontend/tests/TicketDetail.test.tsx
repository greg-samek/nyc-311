import { describe, expect, it } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { TicketDetail } from "../src/routes/TicketDetail";
import { server } from "./msw/server";
import { sampleTicket } from "./msw/handlers";

function renderAt(ticketNumber: string) {
  return render(
    <MemoryRouter initialEntries={[`/tickets/${ticketNumber}`]}>
      <Routes>
        <Route path="/tickets/:ticketNumber" element={<TicketDetail />} />
      </Routes>
    </MemoryRouter>,
  );
}

describe("TicketDetail — loading and success", () => {
  it("shows a loading message while fetching", () => {
    server.use(http.get("/api/tickets/:ticketNumber", () => new Promise(() => {})));
    renderAt("SR-1001");
    expect(screen.getByText("Loading ticket…")).toBeInTheDocument();
  });

  it("renders the ticket once it loads", async () => {
    renderAt("SR-1001");
    await waitFor(() => expect(screen.getByText("Service Ticket SR-1001")).toBeInTheDocument());
    expect(screen.getByText(sampleTicket.status)).toBeInTheDocument();
    expect(screen.getByText("NYPD")).toBeInTheDocument();
    expect(screen.getByText("Noise")).toBeInTheDocument();
    expect(screen.getByText("Brooklyn")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "KA-100" })).toHaveAttribute("href", "/articles/KA-100");
    expect(screen.getByText(sampleTicket.query!)).toBeInTheDocument();
  });

  it("falls back to '311 General' when the ticket has no agency", async () => {
    server.use(
      http.get("/api/tickets/:ticketNumber", ({ params }) =>
        HttpResponse.json({
          ...sampleTicket,
          ticket_number: params.ticketNumber as string,
          agency: null,
          ka_number: null,
          category: null,
          borough: null,
        }),
      ),
    );
    renderAt("SR-1002");
    await waitFor(() => expect(screen.getByText("Service Ticket SR-1002")).toBeInTheDocument());
    expect(screen.getByText("311 General")).toBeInTheDocument();
    expect(screen.getAllByText("—").length).toBeGreaterThanOrEqual(3);
  });

  it("does not render the 'What you reported' section when query is empty", async () => {
    server.use(
      http.get("/api/tickets/:ticketNumber", ({ params }) =>
        HttpResponse.json({ ...sampleTicket, ticket_number: params.ticketNumber as string, query: null }),
      ),
    );
    renderAt("SR-1003");
    await waitFor(() => expect(screen.getByText("Service Ticket SR-1003")).toBeInTheDocument());
    expect(screen.queryByText("What you reported")).toBeNull();
  });
});

describe("TicketDetail — errors", () => {
  it("shows the error detail and a link back to file a new ticket", async () => {
    server.use(
      http.get("/api/tickets/:ticketNumber", () =>
        HttpResponse.json({ detail: "No ticket with that number." }, { status: 404 }),
      ),
    );
    renderAt("SR-404");
    await waitFor(() => expect(screen.getByText("No ticket with that number.")).toBeInTheDocument());
    expect(screen.getByRole("link", { name: "File a new ticket" })).toHaveAttribute("href", "/");
  });
});
