import type { Ticket } from "../api";
import { Button } from "./Button";

export type Stage = "intake" | "routed" | "filed";

interface DocketProps {
  borough: string;
  category: string;
  agency: string;
  kaNumber: string;
  ticketNumber: string;
  stage: Stage;
  filed: boolean;
  filedAt: string;
  canFile: boolean;
  onFile: () => void;
  onClear: () => void;
}

function Row({ label, value, empty }: { label: string; value: string; empty?: string }) {
  const isEmpty = !value;
  return (
    <div className="docket-row">
      <span className="docket-key mono">{label}</span>
      <span className={`docket-val${isEmpty ? " empty" : ""}`}>{isEmpty ? empty ?? "—" : value}</span>
    </div>
  );
}

export function Docket({
  borough,
  category,
  agency,
  kaNumber,
  ticketNumber,
  stage,
  filed,
  filedAt,
  canFile,
  onFile,
  onClear,
}: DocketProps) {
  const stageLabel = filed ? "Filed" : stage === "routed" ? "Routed" : "Intake";
  const announcement = filed
    ? `Filed: ${ticketNumber}, routed to ${agency}.`
    : stage === "routed"
      ? `Routed to ${agency}.`
      : "Intake in progress.";

  return (
    <aside className="docket" aria-label="Service ticket docket">
      <div className="docket-head">
        <span className="docket-head-title">Service Ticket</span>
        <span className="docket-head-no mono">{filed ? ticketNumber : "DRAFT"}</span>
      </div>
      <div className="docket-body">
        <Row label="Filed by" value="resident" empty="you" />
        <Row label="Borough" value={borough} empty="not set" />
        <Row label="Category" value={category} empty="not set" />
        <Row label="Routed to" value={agency} />
        <Row label="Article" value={kaNumber} />
        <Row label="Filed" value={filedAt} />

        <div className="docket-status" aria-live="polite">
          <span className={`stage stage--${stage}`}>
            <span className="pip" aria-hidden="true" />
            {stageLabel}
          </span>
          <span className="docket-stamp mono">{filed ? "FILED" : "DRAFT"}</span>
        </div>
        <span className="sr-only" aria-live="polite">
          {announcement}
        </span>

        <div className="docket-actions">
          <Button onClick={onFile} disabled={!canFile}>
            {filed ? "Filed ✓" : "File ticket"}
          </Button>
          <Button variant="ghost" onClick={onClear}>
            Clear draft
          </Button>
        </div>
      </div>
    </aside>
  );
}

export type { Ticket };