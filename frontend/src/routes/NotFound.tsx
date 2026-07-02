import { Link } from "react-router-dom";
import { Masthead } from "../components/Masthead";
import { Button } from "../components/Button";

export function NotFound() {
  return (
    <>
      <Masthead />
      <section className="detail">
        <div className="detail-error">
          <h2>That page isn't in the system.</h2>
          <p>The link may be wrong, or the ticket may not have been filed yet.</p>
          <Link to="/"><Button>Back to intake</Button></Link>
        </div>
      </section>
    </>
  );
}