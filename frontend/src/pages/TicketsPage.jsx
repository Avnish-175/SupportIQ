import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { fetchDepartments, fetchTickets } from "../api/client";
import TicketCard from "../components/TicketCard";
import { useAuth } from "../context/AuthContext";

const PAGE_SIZE = 20;

export default function TicketsPage() {
  const { selectedOrganization } = useAuth();
  const [tickets, setTickets] = useState([]);
  const [departments, setDepartments] = useState([]);
  const [statusFilter, setStatusFilter] = useState("");
  const [priorityFilter, setPriorityFilter] = useState("");
  const [departmentFilter, setDepartmentFilter] = useState("");
  const [assignedFilter, setAssignedFilter] = useState("");
  const [searchInput, setSearchInput] = useState("");
  const [searchQuery, setSearchQuery] = useState("");
  const [page, setPage] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!selectedOrganization) return;
    fetchDepartments(selectedOrganization.id)
      .then(setDepartments)
      .catch(() => setDepartments([]));
  }, [selectedOrganization]);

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
      priority: priorityFilter || undefined,
      department_id: departmentFilter || undefined,
      assigned: assignedFilter || undefined,
      search: searchQuery || undefined,
      limit: PAGE_SIZE,
      offset: page * PAGE_SIZE,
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
  }, [
    selectedOrganization,
    statusFilter,
    priorityFilter,
    departmentFilter,
    assignedFilter,
    searchQuery,
    page,
  ]);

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

  const handleSearchSubmit = (event) => {
    event.preventDefault();
    setPage(0);
    setSearchQuery(searchInput.trim());
  };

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

      <form
        onSubmit={handleSearchSubmit}
        style={{ display: "flex", gap: "0.75rem", marginTop: "1rem", flexWrap: "wrap" }}
      >
        <input
          type="search"
          value={searchInput}
          onChange={(e) => setSearchInput(e.target.value)}
          placeholder="Search #number, subject, or description..."
          aria-label="Search tickets"
          style={{ minWidth: "220px", flex: "1" }}
        />
        <button type="submit" className="btn btn-secondary">
          Search
        </button>

        <select
          value={statusFilter}
          onChange={(e) => {
            setPage(0);
            setStatusFilter(e.target.value);
          }}
          aria-label="Filter by status"
        >
          <option value="">All Statuses</option>
          <option value="OPEN">Open</option>
          <option value="IN_PROGRESS">In Progress</option>
          <option value="WAITING_FOR_CUSTOMER">Waiting for Customer</option>
          <option value="RESOLVED">Resolved</option>
          <option value="CLOSED">Closed</option>
        </select>

        <select
          value={priorityFilter}
          onChange={(e) => {
            setPage(0);
            setPriorityFilter(e.target.value);
          }}
          aria-label="Filter by priority"
        >
          <option value="">All Priorities</option>
          <option value="LOW">Low</option>
          <option value="MEDIUM">Medium</option>
          <option value="HIGH">High</option>
          <option value="URGENT">Urgent</option>
        </select>

        <select
          value={departmentFilter}
          onChange={(e) => {
            setPage(0);
            setDepartmentFilter(e.target.value);
          }}
          aria-label="Filter by department"
        >
          <option value="">All Departments</option>
          {departments.map((d) => (
            <option key={d.id} value={d.id}>
              {d.name}
            </option>
          ))}
        </select>

        {role === "AGENT" && (
          <select
            value={assignedFilter}
            onChange={(e) => {
              setPage(0);
              setAssignedFilter(e.target.value);
            }}
            aria-label="Filter by assignment"
          >
            <option value="">Assigned & Unassigned</option>
            <option value="mine">Assigned to Me</option>
            <option value="unassigned">Unassigned Only</option>
          </select>
        )}
      </form>

      {error && (
        <div className="error-banner" style={{ marginTop: "1rem" }}>
          {error}
        </div>
      )}

      {loading ? (
        <p style={{ marginTop: "1rem" }}>Loading tickets...</p>
      ) : tickets.length === 0 ? (
        <p style={{ marginTop: "1rem", color: "var(--color-text-muted)" }}>
          No tickets found matching your criteria.
        </p>
      ) : (
        <>
          <div className="org-list">
            {tickets.map((ticket) => (
              <TicketCard key={ticket.id} ticket={ticket} />
            ))}
          </div>
          <div style={{ display: "flex", justifyContent: "space-between", marginTop: "1rem" }}>
            <button
              type="button"
              className="btn btn-secondary"
              disabled={page === 0}
              onClick={() => setPage((p) => Math.max(0, p - 1))}
            >
              Previous
            </button>
            <span className="muted-text">Page {page + 1}</span>
            <button
              type="button"
              className="btn btn-secondary"
              disabled={tickets.length < PAGE_SIZE}
              onClick={() => setPage((p) => p + 1)}
            >
              Next
            </button>
          </div>
        </>
      )}
    </section>
  );
}
