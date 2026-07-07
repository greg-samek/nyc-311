import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import type { Article, ApiError } from "../src/api";

// Mock the api module so we control what the component fetches.
const articleMock = vi.fn();
vi.mock("../src/api", () => ({
  api: { article: (...args: unknown[]) => articleMock(...args) },
}));

// Masthead pulls in Seal + a clock with setInterval; stub it to keep tests quiet.
vi.mock("../src/components/Masthead", () => ({
  Masthead: () => <div data-testid="masthead" />,
}));

import { ArticleDetail } from "../src/routes/ArticleDetail";

function renderAt(ka: string) {
  return render(
    <MemoryRouter initialEntries={[`/articles/${ka}`]}>
      <Routes>
        <Route path="/articles/:ka" element={<ArticleDetail />} />
      </Routes>
    </MemoryRouter>,
  );
}

const PARENT: Article = {
  ka_number: "KA-100",
  title: "Noise Complaint",
  category: "Noise",
  subcategories: ["Loud Music"],
  agency: "NYPD",
  help_text: "Summary paragraph.\n\nSecond paragraph.",
  parent_ka: null,
  parent_title: null,
  children: [
    { ka_number: "KA-100-eligibility", title: "Eligibility" },
    { ka_number: "KA-100-how-to-apply", title: "How to Apply" },
  ],
  url: "https://portal.311.nyc.gov/article/?kanumber=KA-100",
};

const CHILD: Article = {
  ka_number: "KA-100-eligibility",
  title: "Eligibility",
  category: "Noise",
  subcategories: ["Loud Music"],
  agency: "NYPD",
  help_text: "You must be a resident.",
  parent_ka: "KA-100",
  parent_title: "Noise Complaint",
  children: [],
  url: "https://portal.311.nyc.gov/article/?kanumber=KA-100#eligibility",
};

beforeEach(() => {
  articleMock.mockReset();
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("ArticleDetail — paragraphs() helper via render", () => {
  it("splits help_text on double newlines into separate <p> elements", async () => {
    articleMock.mockResolvedValue(PARENT);
    renderAt("KA-100");
    await waitFor(() => expect(screen.getByText("Summary paragraph.")).toBeInTheDocument());
    expect(screen.getByText("Second paragraph.")).toBeInTheDocument();
    // Two distinct <p> nodes inside the help body.
    const body = document.querySelector(".article-help-body");
    expect(body?.querySelectorAll("p").length).toBe(2);
  });

  it("collapses single newlines within a paragraph (no split)", async () => {
    articleMock.mockResolvedValue({
      ...PARENT,
      help_text: "Line one.\nLine two.\n\nParagraph two.",
      children: [],
    });
    renderAt("KA-100");
    await waitFor(() => expect(screen.getByText(/Line one\./)).toBeInTheDocument());
    const body = document.querySelector(".article-help-body");
    // Single-newline text stays as one <p>; the blank line starts a second.
    expect(body?.querySelectorAll("p").length).toBe(2);
    expect(screen.getByText("Paragraph two.")).toBeInTheDocument();
  });

  it("trims and drops empty paragraphs", async () => {
    articleMock.mockResolvedValue({
      ...PARENT,
      help_text: "Real text.\n\n\n\n   \n\nAfter gaps.",
      children: [],
    });
    renderAt("KA-100");
    await waitFor(() => expect(screen.getByText("Real text.")).toBeInTheDocument());
    const body = document.querySelector(".article-help-body");
    expect(body?.querySelectorAll("p").length).toBe(2);
  });
});

describe("ArticleDetail — parent article rendering", () => {
  it("shows the 'In this article' list with links to children", async () => {
    articleMock.mockResolvedValue(PARENT);
    renderAt("KA-100");
    await waitFor(() => expect(screen.getByText("In this article")).toBeInTheDocument());
    expect(screen.getByText("Eligibility")).toBeInTheDocument();
    expect(screen.getByText("How to Apply")).toBeInTheDocument();
    // Links point at child KA routes.
    const links = document.querySelectorAll<HTMLAnchorElement>(".article-children-list a");
    expect(links.length).toBe(2);
    expect(links[0].getAttribute("href")).toBe("/articles/KA-100-eligibility");
    expect(links[1].getAttribute("href")).toBe("/articles/KA-100-how-to-apply");
  });

  it("does not show a parent link on a parent article", async () => {
    articleMock.mockResolvedValue(PARENT);
    renderAt("KA-100");
    await waitFor(() => expect(screen.getByText("Noise Complaint")).toBeInTheDocument());
    expect(document.querySelector(".article-parent-link")).toBeNull();
  });

  it("hides the children section when children is empty", async () => {
    articleMock.mockResolvedValue({ ...PARENT, children: [] });
    renderAt("KA-100");
    await waitFor(() => expect(screen.getByText("Noise Complaint")).toBeInTheDocument());
    expect(screen.queryByText("In this article")).toBeNull();
  });
});

describe("ArticleDetail — child article rendering", () => {
  it("shows the 'Part of {parent_title}' link pointing at the parent", async () => {
    articleMock.mockResolvedValue(CHILD);
    renderAt("KA-100-eligibility");
    await waitFor(() => expect(screen.getByText(/Part of/)).toBeInTheDocument());
    const link = document.querySelector<HTMLAnchorElement>(".article-parent-link");
    expect(link).not.toBeNull();
    expect(link?.getAttribute("href")).toBe("/articles/KA-100");
    expect(link?.textContent).toContain("Noise Complaint");
  });

  it("does not render a children list on a child article", async () => {
    articleMock.mockResolvedValue(CHILD);
    renderAt("KA-100-eligibility");
    await waitFor(() => expect(screen.getByText("Eligibility")).toBeInTheDocument());
    expect(screen.queryByText("In this article")).toBeNull();
  });

  it("falls back to parent_ka in the link text when parent_title is null", async () => {
    articleMock.mockResolvedValue({ ...CHILD, parent_title: null });
    renderAt("KA-100-eligibility");
    await waitFor(() => expect(screen.getByText(/Part of/)).toBeInTheDocument());
    const link = document.querySelector<HTMLAnchorElement>(".article-parent-link");
    expect(link?.textContent).toContain("KA-100");
  });
});

describe("ArticleDetail — loading and error states", () => {
  it("shows a loading message while fetching", async () => {
    // Never resolves — keeps loading state.
    articleMock.mockReturnValue(new Promise(() => {}));
    renderAt("KA-100");
    expect(screen.getByText("Loading article…")).toBeInTheDocument();
  });

  it("renders the error detail and what_to_do on failure", async () => {
    const err: ApiError = { detail: "No article with number KA-404.", what_to_do: "Check the KA number." };
    articleMock.mockRejectedValue(err);
    renderAt("KA-404");
    await waitFor(() => expect(screen.getByText("No article with number KA-404.")).toBeInTheDocument());
    expect(screen.getByText("Check the KA number.")).toBeInTheDocument();
  });
});