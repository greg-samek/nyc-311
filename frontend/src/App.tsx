import { BrowserRouter, Route, Routes } from "react-router-dom";
import { Home } from "./routes/Home";
import { ArticleDetail } from "./routes/ArticleDetail";
import { TicketDetail } from "./routes/TicketDetail";
import { NotFound } from "./routes/NotFound";
import "./tokens.css";
import "./global.css";
import "./components.css";

export default function App() {
  return (
    <BrowserRouter>
      <div className="app">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/articles/:ka" element={<ArticleDetail />} />
          <Route path="/tickets/:ticketNumber" element={<TicketDetail />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </div>
    </BrowserRouter>
  );
}