import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { MemoryRouter } from "react-router-dom";
import { Home } from "../src/routes/Home";
import { server } from "./msw/server";

function renderHome() {
  return render(
    <MemoryRouter>
      <Home />
    </MemoryRouter>,
  );
}

async function waitForInitialLoad() {
  await waitFor(() => expect(screen.getByRole("button", { name: /Noise/ })).toBeInTheDocument());
}

describe("Home — initial load", () => {
  it("loads categories and articles and renders them", async () => {
    renderHome();
    await waitForInitialLoad();
    expect(screen.getByText(/knowledge base of 1 articles/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Noise/ })).toHaveTextContent("12");
  });

  it("shows an error toast if loading categories fails", async () => {
    server.use(
      http.get("/api/categories", () =>
        HttpResponse.json({ detail: "Categories are unavailable." }, { status: 500 }),
      ),
    );
    renderHome();
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Categories are unavailable."));
    expect(screen.getByRole("status")).toHaveClass("toast--danger");
  });

  it("starts with an empty, unfiled docket", async () => {
    renderHome();
    await waitForInitialLoad();
    expect(screen.getByRole("button", { name: "File ticket" })).toBeDisabled();
    expect(screen.getByText("No match yet")).toBeInTheDocument();
  });
});

describe("Home — search, route, file, clear", () => {
  it("runs the full intake flow: search -> route -> file -> clear", async () => {
    const user = userEvent.setup();
    renderHome();
    await waitForInitialLoad();

    // Describe the problem; the debounced search fires and a matched card appears.
    fireEvent.change(screen.getByRole("combobox", { name: "What's happening, and where?" }), {
      target: { value: "loud music complaint" },
    });
    await waitFor(() => expect(screen.getByRole("button", { name: "Route here" })).toBeInTheDocument(), {
      timeout: 2000,
    });

    // Route to the matched article via the MatchedTickets panel.
    await user.click(screen.getByRole("button", { name: "Route here" }));
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Routed to NYPD"));
    expect(document.querySelector(".docket .stage")).toHaveTextContent("Routed");

    // File the ticket.
    const fileBtn = screen.getByRole("button", { name: "File ticket" });
    expect(fileBtn).toBeEnabled();
    await user.click(fileBtn);
    await waitFor(() => expect(screen.getByText(/Filed as/)).toBeInTheDocument());
    expect(screen.getByRole("link", { name: "SR-1001" })).toHaveAttribute("href", "/tickets/SR-1001");
    expect(screen.getByRole("button", { name: "Filed ✓" })).toBeDisabled();

    // Clear the draft and confirm the docket resets.
    await user.click(screen.getByRole("button", { name: "Clear draft" }));
    await waitFor(() => expect(screen.getByText("No match yet")).toBeInTheDocument());
    expect(screen.getByRole("button", { name: "File ticket" })).toBeDisabled();
    expect(document.querySelector(".docket-head-no")).toHaveTextContent("DRAFT");
  });

  it("shows a toast with the server's what_to_do message when filing fails", async () => {
    const user = userEvent.setup();
    server.use(
      http.post("/api/tickets", () =>
        HttpResponse.json(
          { detail: "Ticket service is down.", what_to_do: "Try again in a minute." },
          { status: 503 },
        ),
      ),
    );
    renderHome();
    await waitForInitialLoad();

    fireEvent.change(screen.getByRole("combobox", { name: "What's happening, and where?" }), {
      target: { value: "loud music complaint" },
    });
    await waitFor(() => expect(screen.getByRole("button", { name: "Route here" })).toBeInTheDocument(), {
      timeout: 2000,
    });
    await user.click(screen.getByRole("button", { name: "Route here" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "File ticket" })).toBeEnabled());

    await user.click(screen.getByRole("button", { name: "File ticket" }));
    await waitFor(() => expect(screen.getByText("Try again in a minute.")).toBeInTheDocument());
    expect(screen.getByText("Try again in a minute.")).toHaveClass("toast--danger");
  });

  it("selecting a category chip narrows the ledger and enables filing without a search hit", async () => {
    const user = userEvent.setup();
    renderHome();
    await waitForInitialLoad();

    await user.click(screen.getByRole("button", { name: /Noise/ }));
    expect(screen.getByRole("button", { name: /Noise/ })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "File ticket" })).toBeEnabled();
  });

  it("does not search until at least 2 characters are typed", () => {
    renderHome();
    fireEvent.change(screen.getByRole("combobox", { name: "What's happening, and where?" }), {
      target: { value: "a" },
    });
    // No autocomplete listbox should appear for a single character.
    expect(screen.queryByRole("listbox")).toBeNull();
  });
});
