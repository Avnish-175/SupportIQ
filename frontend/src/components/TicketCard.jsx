import { Link } from "react-router-dom";
import PriorityBadge from "./PriorityBadge";
import StatusBadge from "./StatusBadge";

export default function TicketCard({ ticket }) {
  return (
    <div className="org-item" style={{ alignItems: "flex-start", gap: "1rem" }}>
      <div style={{ flex: 1 }}>
        <div style={{ display: "flex", gap: "0.5rem", alignItems: "center", flexWrap: "wrap" }}>
          <Link
            to={`/tickets/${ticket.id}`}
            style={{ fontWeight: 700, color: "var(--color-text)", textDecoration: "none" }}
          >
            #{ticket.ticket_number} — {ticket.subject}
          </Link>
          <StatusBadge status={ticket.status} />
          <PriorityBadge priority={ticket.priority} />
        </div>
        <div style={{ fontSize: "0.8125rem", color: "var(--color-text-muted)", marginTop: "0.25rem" }}>
          Category: {ticket.category} · Created:{" "}
          {new Date(ticket.created_at).toLocaleString()}
        </div>
      </div>
      <Link to={`/tickets/${ticket.id}`} className="btn btn-secondary">
        View
      </Link>
    </div>
  );
}
