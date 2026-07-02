import { useCallback, useEffect, useRef, useState } from "react";

export interface ToastMsg {
  id: number;
  text: string;
  danger?: boolean;
}

let nextId = 1;

/** Imperative toast controller so any component can announce a result. */
export function useToast() {
  const [toasts, setToasts] = useState<ToastMsg[]>([]);
  const timeoutRef = useRef<number | null>(null);

  const dismiss = useCallback((id: number) => setToasts((t) => t.filter((x) => x.id !== id)), []);

  const show = useCallback((text: string, danger = false, ms = 2600) => {
    const id = nextId++;
    setToasts((t) => [...t, { id, text, danger }]);
    window.setTimeout(() => dismiss(id), ms);
  }, [dismiss]);

  useEffect(() => () => {
    if (timeoutRef.current) window.clearTimeout(timeoutRef.current);
  }, []);

  return { show, toasts };
}

export function ToastRegion({ toasts }: { toasts: ToastMsg[] }) {
  return (
    <div className="toast-region" role="region" aria-label="Notifications" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className={`toast${t.danger ? " toast--danger" : ""}`} role="status">
          {t.text}
        </div>
      ))}
    </div>
  );
}