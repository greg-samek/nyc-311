/* Typed fetch wrappers for the NYC 311 API.
 * The client renders exactly what the server returns; it never guesses
 * agencies, categories, or ticket numbers.
 */

export type Agency = string;

export interface Category {
  category: string;
  subcategories: string[];
  article_count: number;
}

export interface ArticleChild {
  ka_number: string;
  title: string | null;
}

export interface Article {
  ka_number: string | null;
  title: string | null;
  category: string | null;
  subcategories: string[];
  agency: Agency;
  help_text: string | null;
  parent_ka: string | null;
  parent_title: string | null;
  children: ArticleChild[];
  url: string | null;
}

export interface SearchHit {
  ka_number: string | null;
  title: string | null;
  category: string | null;
  subcategories: string[];
  agency: Agency;
  distance: number;
  rank: number;
}

export interface ClassificationEntry {
  category: string;
  subcategory: string | null;
}

export interface SearchResponse {
  query: string;
  strategy: string;
  hits: SearchHit[];
  classification: ClassificationEntry[];
}

export interface TicketIn {
  ka_number?: string | null;
  query?: string | null;
  category?: string | null;
  borough?: string | null;
}

export interface Ticket {
  ticket_number: string;
  ka_number: string | null;
  query: string | null;
  category: string | null;
  borough: string | null;
  agency: string | null;
  status: "filed" | "in_progress" | "resolved";
  created_at: string;
  updated_at: string;
}

export interface ApiError {
  detail: string;
  what_to_do?: string;
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  const ct = res.headers.get("content-type") ?? "";
  if (!res.ok) {
    let body: ApiError = { detail: `Request failed (${res.status})` };
    if (ct.includes("application/json")) {
      body = (await res.json()) as ApiError;
    }
    const whatToDo = res.headers.get("X-What-To-Do");
    if (whatToDo && !body.what_to_do) body.what_to_do = whatToDo;
    throw body;
  }
  if (ct.includes("application/json")) return (await res.json()) as T;
  return undefined as unknown as T;
}

export const api = {
  health: () => req<{ status: string }>("/api/health"),

  categories: () => req<Category[]>("/api/categories"),

  articles: (params: {
    category?: string;
    subcategory?: string;
    q?: string;
    limit?: number;
    offset?: number;
  } = {}) => {
    const sp = new URLSearchParams();
    if (params.category) sp.set("category", params.category);
    if (params.subcategory) sp.set("subcategory", params.subcategory);
    if (params.q) sp.set("q", params.q);
    if (params.limit) sp.set("limit", String(params.limit));
    if (params.offset) sp.set("offset", String(params.offset));
    const qs = sp.toString();
    return req<Article[]>(`/api/articles${qs ? "?" + qs : ""}`);
  },

  article: (ka: string) => req<Article>(`/api/articles/${ka}`),

  search: (q: string, k = 6, strategy: "naive" | "category-enhanced" | "hybrid" | "hybrid-reranked" = "hybrid-reranked") => {
    const sp = new URLSearchParams({ q, k: String(k), strategy });
    return req<SearchResponse>(`/api/search?${sp.toString()}`);
  },

  createTicket: (body: TicketIn) =>
    req<Ticket>("/api/tickets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  ticket: (ticketNumber: string) => req<Ticket>(`/api/tickets/${ticketNumber}`),
};