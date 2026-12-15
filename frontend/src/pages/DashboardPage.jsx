import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchTicketSummary } from "../api/client";
import { useAuth } from "../context/AuthContext";

export default function DashboardPage() {
  const { selectedOrganization } = useAuth();
  const [summary, setSummary] = useState(null);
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
    fetchTicketSummary(selectedOrganization.id)
      .then((data) => {
        if (!cancelled) setSummary(data);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message || "Failed to load dashboard analytics.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedOrganization]);

  if (!selectedOrganization) {
    return (
      <section className="card">
        <h1>SupportIQ Dashboard</h1>
        <p>
          Please <Link to="/organizations">select or create an organization</Link> to view analytics.
        </p>
      </section>
    );
  }

  if (loading) {
    return (
      <section className="card">
        <h1>{selectedOrganization.name} — Dashboard</h1>
        <p>Loading analytics...</p>
      </section>
    );
  }

  if (error) {
    return (
      <section className="card">
        <h1>{selectedOrganization.name} — Dashboard</h1>
        <div className="error-banner">{error}</div>
      </section>
    );
  }

  if (!summary || summary.total === 0) {
    return (
      <section className="card">
        <h1>{selectedOrganization.name} — Dashboard</h1>
        <p className="muted-text">
          No tickets have been created yet for this view.
        </p>
        <Link to="/tickets" className="btn btn-primary">
          Go to Tickets
        </Link>
      </section>
    );
  }

  const kpis = [
    { label: "Total Tickets", value: summary.total },
    { label: "Open", value: summary.open },
    { label: "In Progress", value: summary.in_progress },
    { label: "Resolved", value: summary.resolved },
    { label: "Closed", value: summary.closed },
    { label: "Unassigned", value: summary.unassigned },
  ];

  return (
    <div style={{ display: "grid", gap: "1.5rem" }}>
      <section className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "1rem" }}>
          <h1 style={{ margin: 0 }}>{selectedOrganization.name} — Analytics</h1>
          <Link to="/tickets" className="btn btn-secondary">
            View Tickets
          </Link>
        </div>
        <div className="kpi-grid">
          {kpis.map((item) => (
            <div key={item.label} className="kpi-card">
              <div className="kpi-label">{item.label}</div>
              <div className="kpi-value">{item.value}</div>
            </div>
          ))}
        </div>
      </section>

      <div className="chart-grid">
        <section className="card">
          <h2>Tickets by Status</h2>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={summary.by_status}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis allowDecimals={false} />
              <Tooltip />
              <Bar dataKey="count" fill="#2563eb" />
            </BarChart>
          </ResponsiveContainer>
        </section>

        <section className="card">
          <h2>Tickets by Priority</h2>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={summary.by_priority}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis allowDecimals={false} />
              <Tooltip />
              <Bar dataKey="count" fill="#0ea5e9" />
            </BarChart>
          </ResponsiveContainer>
        </section>

        <section className="card">
          <h2>Tickets by Department</h2>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={summary.by_department}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis allowDecimals={false} />
              <Tooltip />
              <Bar dataKey="count" fill="#16a34a" />
            </BarChart>
          </ResponsiveContainer>
        </section>

        <section className="card">
          <h2>Daily Ticket Creation Trend</h2>
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={summary.daily_trend}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="date" />
              <YAxis allowDecimals={false} />
              <Tooltip />
              <Line type="monotone" dataKey="count" stroke="#2563eb" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </section>
      </div>
    </div>
  );
}
