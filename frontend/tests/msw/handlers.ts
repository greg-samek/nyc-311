import { http, HttpResponse } from "msw";
import type { Article, Category, SearchResponse, Ticket } from "../../src/api";

/**
 * Baseline handlers used by every test unless overridden with `server.use(...)`.
 * Keep these minimal and generic — tests that care about specific payloads
 * should override the relevant route with `server.use()`.
 */

export const sampleCategory: Category = {
  category: "Noise",
  subcategories: ["Loud Music", "Construction"],
  article_count: 12,
};

export const sampleArticle: Article = {
  ka_number: "KA-100",
  title: "Noise Complaint",
  category: "Noise",
  subcategories: ["Loud Music"],
  agency: "NYPD",
  help_text: "Call 311 to report noise.",
  parent_ka: null,
  parent_title: null,
  children: [],
  url: "https://portal.311.nyc.gov/article/?kanumber=KA-100",
};

export const sampleSearchResponse: SearchResponse = {
  query: "loud music",
  strategy: "hybrid-reranked",
  hits: [
    {
      ka_number: "KA-100",
      title: "Noise Complaint",
      category: "Noise",
      subcategories: ["Loud Music"],
      agency: "NYPD",
      distance: 0.1,
      rank: 1,
    },
  ],
  classification: [{ category: "Noise", subcategory: "Loud Music" }],
};

export const sampleTicket: Ticket = {
  ticket_number: "SR-1001",
  ka_number: "KA-100",
  query: "Loud music next door",
  category: "Noise",
  borough: "Brooklyn",
  agency: "NYPD",
  status: "filed",
  created_at: "2026-01-01T12:00:00Z",
  updated_at: "2026-01-01T12:00:00Z",
};

export const handlers = [
  http.get("/api/health", () => HttpResponse.json({ status: "ok" })),

  http.get("/api/categories", () => HttpResponse.json([sampleCategory])),

  http.get("/api/articles", () => HttpResponse.json([sampleArticle])),

  http.get("/api/articles/:ka", ({ params }) =>
    HttpResponse.json({ ...sampleArticle, ka_number: params.ka as string }),
  ),

  http.get("/api/search", () => HttpResponse.json(sampleSearchResponse)),

  http.post("/api/tickets", () => HttpResponse.json(sampleTicket, { status: 201 })),

  http.get("/api/tickets/:ticketNumber", ({ params }) =>
    HttpResponse.json({ ...sampleTicket, ticket_number: params.ticketNumber as string }),
  ),
];
