import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { fetchTickets } from "../api/client";
import TicketCard from "../components/TicketCard";
import { useAuth } from "../context/AuthContext";

export default function TicketsPage() {
  const { selectedOrganization } = useAuth();
  const [tickets, setTickets] = useState([]);
  const [statusFilter, setStatusFilter] = useState("");
  const [assignedFilter, setAssignedFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!selectedOrganization) {
      setLoading(false);
      return;
    }

    let cancelled = false;
    setLoading(true);
    setError("");
    fetchTickets(selectedOrganization.id, {
      status: statusFilter || undefined,
      assigned: assignedFilter || undefined,
    })
      .then((data) => {
        if (!cancelled) setTickets(data);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message || "Failed to load tickets.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedOrganization, statusFilter, assignedFilter]);

  if (!selectedOrganization) {
    return (
      <section className="card">
        <h1>Tickets</h1>
        <p>
          Please <Link to="/organizations">select an organization</Link> first.
        </p>
      </section>
    );
  }

  const role = selectedOrganization.role;
  const heading =
    role === "CUSTOMER"
      ? "My Tickets"
      : role === "AGENT"
        ? "Agent Ticket Queue"
        : "All Organization Tickets";

  return (
    <section className="card">
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "1rem",
        }}
      >
        <h1 style={{ margin: 0 }}>{heading}</h1>
        {role === "CUSTOMER" && (
          <Link to="/tickets/new" className="btn btn-primary">
            Create Ticket
          </Link>
        )}
      </div>

      <div style={{ display: "flex", gap: "0.75rem", marginTop: "1rem", flexWrap: "wrap" }}>
        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          aria-label="Filter by status"
        >
          <option value="">All Statuses</option>
          <option value="OPEN">Open</option>
          <option value="IN_PROGRESS">In Progress</option>
          <option value="WAITING_FOR_CUSTOMER">Waiting for Customer</option>
          <option value="RESOLVED">Resolved</option>
          <option value="CLOSED">Closed</option>
        </select>

        {role === "AGENT" && (
          <select
            value={assignedFilter}
            onChange={(e) => setAssignedFilter(e.target.value)}
            aria-label="Filter by assignment"
          >
            <option value="">Assigned & Unassigned</option>
            <option value="mine">Assigned to Me</option>
            <option value="unassigned">Unassigned Only</option>
          </select>
        )}
      </div>

      {error && (
        <div className="error-banner" style={{ marginTop: "1rem" }}>
          {error}
        </div>
      )}

      {loading ? (
        <p style={{ marginTop: "1rem" }}>Loading tickets...</p>
      ) : tickets.length === 0 ? (
        <p style={{ marginTop: "1rem", color: "var(--color-text-muted)" }}>
          No tickets found.
        </p>
      ) : (
        <div className="org-list">
          {tickets.map((ticket) => (
            <TicketCard key={ticket.id} ticket={ticket} />
          ))}
        </div>
      )}
    </section>
  );
}
