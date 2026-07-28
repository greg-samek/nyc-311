import { describe, expect, it } from "vitest";
import { http, HttpResponse } from "msw";
import { server } from "./msw/server";
import { api } from "../src/api";
import type { ApiError } from "../src/api";
import { sampleArticle, sampleCategory, sampleSearchResponse, sampleTicket } from "./msw/handlers";

describe("api.health", () => {
  it("returns the health payload", async () => {
    await expect(api.health()).resolves.toEqual({ status: "ok" });
  });
});

describe("api.categories", () => {
  it("returns the category list", async () => {
    await expect(api.categories()).resolves.toEqual([sampleCategory]);
  });
});

describe("api.articles", () => {
  it("hits /api/articles with no query string when called with no params", async () => {
    let seenUrl = "";
    server.use(
      http.get("/api/articles", ({ request }) => {
        seenUrl = request.url;
        return HttpResponse.json([sampleArticle]);
      }),
    );
    await api.articles();
    expect(new URL(seenUrl).search).toBe("");
  });

  it("serializes category, subcategory, q, limit, and offset onto the query string", async () => {
    let seenUrl = "";
    server.use(
      http.get("/api/articles", ({ request }) => {
        seenUrl = request.url;
        return HttpResponse.json([sampleArticle]);
      }),
    );
    await api.articles({ category: "Noise", subcategory: "Loud Music", q: "music", limit: 10, offset: 5 });
    const params = new URL(seenUrl).searchParams;
    expect(params.get("category")).toBe("Noise");
    expect(params.get("subcategory")).toBe("Loud Music");
    expect(params.get("q")).toBe("music");
    expect(params.get("limit")).toBe("10");
    expect(params.get("offset")).toBe("5");
  });

  it("omits falsy/zero params (limit: 0, offset: 0 are not sent)", async () => {
    let seenUrl = "";
    server.use(
      http.get("/api/articles", ({ request }) => {
        seenUrl = request.url;
        return HttpResponse.json([]);
      }),
    );
    await api.articles({ limit: 0, offset: 0 });
    expect(new URL(seenUrl).search).toBe("");
  });
});

describe("api.article", () => {
  it("fetches a single article by KA number", async () => {
    await expect(api.article("KA-100")).resolves.toEqual(sampleArticle);
  });
});

describe("api.search", () => {
  it("sends q, k, and strategy as query params", async () => {
    let seenUrl = "";
    server.use(
      http.get("/api/search", ({ request }) => {
        seenUrl = request.url;
        return HttpResponse.json(sampleSearchResponse);
      }),
    );
    await api.search("loud music", 3, "naive");
    const params = new URL(seenUrl).searchParams;
    expect(params.get("q")).toBe("loud music");
    expect(params.get("k")).toBe("3");
    expect(params.get("strategy")).toBe("naive");
  });

  it("defaults k to 6 and strategy to hybrid-reranked", async () => {
    let seenUrl = "";
    server.use(
      http.get("/api/search", ({ request }) => {
        seenUrl = request.url;
        return HttpResponse.json(sampleSearchResponse);
      }),
    );
    await api.search("loud music");
    const params = new URL(seenUrl).searchParams;
    expect(params.get("k")).toBe("6");
    expect(params.get("strategy")).toBe("hybrid-reranked");
  });

  it("returns the parsed search response", async () => {
    await expect(api.search("loud music")).resolves.toEqual(sampleSearchResponse);
  });
});

describe("api.createTicket", () => {
  it("POSTs JSON and returns the created ticket", async () => {
    let receivedBody: unknown;
    let receivedMethod = "";
    let receivedContentType: string | null = null;
    server.use(
      http.post("/api/tickets", async ({ request }) => {
        receivedMethod = request.method;
        receivedContentType = request.headers.get("content-type");
        receivedBody = await request.json();
        return HttpResponse.json(sampleTicket, { status: 201 });
      }),
    );
    const result = await api.createTicket({ ka_number: "KA-100", query: "loud music" });
    expect(receivedMethod).toBe("POST");
    expect(receivedContentType).toContain("application/json");
    expect(receivedBody).toEqual({ ka_number: "KA-100", query: "loud music" });
    expect(result).toEqual(sampleTicket);
  });
});

describe("api.ticket", () => {
  it("fetches a ticket by ticket number", async () => {
    await expect(api.ticket("SR-1001")).resolves.toEqual(sampleTicket);
  });
});

describe("error handling", () => {
  it("rejects with the parsed JSON error body on a non-2xx JSON response", async () => {
    server.use(
      http.get("/api/articles/:ka", () =>
        HttpResponse.json({ detail: "No article with number KA-404." }, { status: 404 }),
      ),
    );
    await expect(api.article("KA-404")).rejects.toEqual({ detail: "No article with number KA-404." });
  });

  it("falls back to a generic message when the error body isn't JSON", async () => {
    server.use(
      http.get("/api/articles/:ka", () => new HttpResponse("oops", { status: 500 })),
    );
    await expect(api.article("KA-1")).rejects.toEqual({ detail: "Request failed (500)" });
  });

  it("fills in what_to_do from the X-What-To-Do header when the body omits it", async () => {
    server.use(
      http.get("/api/articles/:ka", () =>
        HttpResponse.json(
          { detail: "Something went wrong." },
          { status: 503, headers: { "X-What-To-Do": "Try again shortly." } },
        ),
      ),
    );
    let caught: ApiError | undefined;
    try {
      await api.article("KA-1");
    } catch (e) {
      caught = e as ApiError;
    }
    expect(caught).toEqual({ detail: "Something went wrong.", what_to_do: "Try again shortly." });
  });

  it("prefers what_to_do already present in the JSON body over the header", async () => {
    server.use(
      http.get("/api/articles/:ka", () =>
        HttpResponse.json(
          { detail: "Boom.", what_to_do: "From body." },
          { status: 500, headers: { "X-What-To-Do": "From header." } },
        ),
      ),
    );
    let caught: ApiError | undefined;
    try {
      await api.article("KA-1");
    } catch (e) {
      caught = e as ApiError;
    }
    expect(caught?.what_to_do).toBe("From body.");
  });
});
