import { useEffect, useState } from "react";
import { Seal } from "./Seal";

function Clock() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const id = setInterval(() => setNow(new Date()), 30000);
    return () => clearInterval(id);
  }, []);
  const t = now.toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit", hour12: false });
  return (
    <div className="mast-meta">
      <div>
        <b>{t} ET</b> · New York City
      </div>
      <div>Open 24/7 · 311 / 212-NEW-YORK</div>
    </div>
  );
}

export function Masthead() {
  return (
    <header className="mast">
      <div className="brand">
        <Seal />
        <div>
          <h1>NYC Service Intake</h1>
          <div className="mast-sub mono">portal · knowledge base KA-####</div>
        </div>
      </div>
      <Clock />
    </header>
  );
}