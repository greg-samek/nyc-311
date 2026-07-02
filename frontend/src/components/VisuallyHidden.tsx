import type { ReactNode } from "react";

/** Hides content visually while keeping it for screen readers. */
export function VisuallyHidden({ children }: { children: ReactNode }) {
  return <span className="sr-only">{children}</span>;
}