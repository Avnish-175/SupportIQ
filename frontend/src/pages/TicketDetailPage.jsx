import { useCallback, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  assignTicket,
  closeTicket,
  createTicketMessage,
  fetchDepartments,
  fetchOrganizationMembers,
  fetchTicket,
  fetchTicketAuditLogs,
  fetchTicketMessages,
  reopenTicket,
  resolveTicket,
  runTicketAITriage,
  updateTicket,
} from "../api/client";
import MessageList from "../components/MessageList";
import PriorityBadge from "../components/PriorityBadge";
import StatusBadge from "../components/StatusBadge";
import { useAuth } from "../context/AuthContext";

export default function TicketDetailPage() {
  const { ticketId } = useParams();
  const { selectedOrganization } = useAuth();

  const [ticket, setTicket] = useState(null);
  const [messages, setMessages] = useState([]);
  const [departments, setDepartments] = useState([]);
  const [agents, setAgents] = useState([]);
  const [replyBody, setReplyBody] = useState("");
  const [isInternalNote, setIsInternalNote] = useState(false);
  const [selectedAgentId, setSelectedAgentId] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [triageLoading, setTriageLoading] = useState(false);
  const [triageError, setTriageError] = useState("");
  const [triageUnavailable, setTriageUnavailable] = useState(false);
  const [triageResult, setTriageResult] = useState(null);
  const [auditLogs, setAuditLogs] = useState([]);
  const [sendingMessage, setSendingMessage] = useState(false);

  const role = selectedOrganization?.role;
  const isStaff = role === "AGENT" || role === "ADMIN";
  const isClosed = ticket?.status === "CLOSED";
  const customerMustReopen = role === "CUSTOMER" && ticket?.status === "RESOLVED";
  const canSendOrdinaryReply = ticket?.status !== "CLOSED" && !customerMustReopen;

  const loadData = useCallback(async () => {
    if (!selectedOrganization) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setError("");
    try {
      const [ticketData, messageData, deptData] = await Promise.all([
        fetchTicket(selectedOrganization.id, ticketId),
        fetchTicketMessages(selectedOrganization.id, ticketId),
        fetchDepartments(selectedOrganization.id),
      ]);
      setTicket(ticketData);
      setMessages(messageData);
      setDepartments(deptData);
      setSelectedAgentId(ticketData.assigned_agent_id || "");

      if (isStaff) {
        const [members, logs] = await Promise.all([
          fetchOrganizationMembers(selectedOrganization.id),
          fetchTicketAuditLogs(selectedOrganization.id, ticketId).catch(() => []),
        ]);
        setAgents(
          members.filter((m) => m.is_active && (m.role === "AGENT" || m.role === "ADMIN"))
        );
        setAuditLogs(logs);
      }
    } catch (err) {
      setError(err.message || "Failed to load ticket.");
    } finally {
      setLoading(false);
    }
  }, [selectedOrganization, ticketId, isStaff]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  if (!selectedOrganization) {
    return (
      <section className="card">
        <p>Please <Link to="/organizations">select an organization</Link> first.</p>
      </section>
    );
  }

  if (loading) {
    return <section className="card"><p>Loading ticket...</p></section>;
  }

  if (!ticket) {
    return (
      <section className="card">
        {error && <div className="error-banner">{error}</div>}
        <Link to="/tickets">Back to Tickets</Link>
      </section>
    );
  }

  const handleUpdate = async (fields) => {
    setError("");
    try {
      const updated = await updateTicket(selectedOrganization.id, ticket.id, fields);
      setTicket(updated);
    } catch (err) {
      setError(err.message || "Failed to update ticket.");
    }
  };

  const handleAssign = async () => {
    if (!selectedAgentId) return;
    setError("");
    try {
      const updated = await assignTicket(selectedOrganization.id, ticket.id, {
        agent_id: selectedAgentId,
      });
      setTicket(updated);
    } catch (err) {
      setError(err.message || "Failed to assign ticket.");
    }
  };

  const handleTransition = async (actionFn) => {
    setError("");
    try {
      const updated = await actionFn(selectedOrganization.id, ticket.id);
      setTicket(updated);
    } catch (err) {
      setError(err.message || "Failed to update ticket status.");
    }
  };

  const handleRunAITriage = async () => {
    if (!isStaff || triageLoading) return;
    setTriageLoading(true);
    setTriageError("");
    setTriageUnavailable(false);
    setTriageResult(null);
    try {
      const result = await runTicketAITriage(selectedOrganization.id, ticket.id);
      setTriageResult(result);
    } catch (err) {
      setTriageUnavailable(err.status === 503 || err.code === "model_unavailable");
      setTriageError(
        err.message || "AI triage could not be completed. Please try again."
      );
    } finally {
      setTriageLoading(false);
    }
  };

  const handleSendMessage = async (event) => {
    event.preventDefault();
    if (sendingMessage) return;
    setError("");
    setSendingMessage(true);
    try {
      await createTicketMessage(selectedOrganization.id, ticket.id, {
        body: replyBody,
        message_type: isStaff && (isInternalNote || isClosed) ? "INTERNAL_NOTE" : undefined,
      });
      setReplyBody("");
      setIsInternalNote(false);
      await loadData();
    } catch (err) {
      setError(err.message || "Failed to send message.");
    } finally {
      setSendingMessage(false);
    }
  };

  return (
    <div style={{ display: "grid", gap: "1.5rem" }}>
      <section className="card">
        <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "0.75rem" }}>
          <div>
            <h1 style={{ margin: "0 0 0.5rem 0" }}>
              #{ticket.ticket_number} — {ticket.subject}
            </h1>
            <div style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
              <StatusBadge status={ticket.status} />
              <PriorityBadge priority={ticket.priority} />
              <span style={{ fontSize: "0.875rem", color: "var(--color-text-muted)" }}>
                Category: {ticket.category}
              </span>
            </div>
          </div>
          <Link to="/tickets" className="btn btn-secondary">Back to Tickets</Link>
        </div>

        {error && <div className="error-banner" style={{ marginTop: "1rem" }}>{error}</div>}
        <p style={{ marginTop: "1rem", whiteSpace: "pre-wrap" }}>{ticket.description}</p>

        {isStaff && (
          <div
            style={{
              display: "flex",
              gap: "0.75rem",
              flexWrap: "wrap",
              marginTop: "1rem",
              paddingTop: "1rem",
              borderTop: "1px solid var(--color-border)",
            }}
          >
            <select
              value={ticket.status}
              onChange={(e) => handleUpdate({ status: e.target.value })}
              aria-label="Status"
              disabled={isClosed && role !== "ADMIN"}
            >
              <option value="OPEN">OPEN</option>
              <option value="IN_PROGRESS">IN_PROGRESS</option>
              <option value="WAITING_FOR_CUSTOMER">WAITING_FOR_CUSTOMER</option>
              <option value="RESOLVED">RESOLVED</option>
              {(role === "ADMIN" || ticket.status === "CLOSED") && <option value="CLOSED">CLOSED</option>}
            </select>

            <select value={ticket.priority} onChange={(e) => handleUpdate({ priority: e.target.value })} aria-label="Priority">
              <option value="LOW">LOW</option>
              <option value="MEDIUM">MEDIUM</option>
              <option value="HIGH">HIGH</option>
              <option value="URGENT">URGENT</option>
            </select>

            <select
              value={ticket.department_id || ""}
              onChange={(e) => handleUpdate({ department_id: e.target.value || null })}
              aria-label="Department"
            >
              <option value="">No Department</option>
              {departments.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
            </select>

            <select value={selectedAgentId} onChange={(e) => setSelectedAgentId(e.target.value)} aria-label="Assign Agent">
              <option value="">Unassigned</option>
              {agents.map((a) => <option key={a.user_id} value={a.user_id}>{a.full_name} ({a.role})</option>)}
            </select>
            <button type="button" className="btn btn-secondary" onClick={handleAssign}>Assign</button>

            {ticket.status !== "RESOLVED" && ticket.status !== "CLOSED" && (
              <button type="button" className="btn btn-primary" onClick={() => handleTransition(resolveTicket)}>Resolve</button>
            )}
            {role === "ADMIN" && ticket.status !== "CLOSED" && (
              <button type="button" className="btn btn-secondary" onClick={() => handleTransition(closeTicket)}>Close</button>
            )}
          </div>
        )}

        {(ticket.status === "RESOLVED" || (ticket.status === "CLOSED" && role === "ADMIN")) && (
          <div style={{ marginTop: "1rem" }}>
            <button type="button" className="btn btn-secondary" onClick={() => handleTransition(reopenTicket)}>
              Reopen Ticket
            </button>
          </div>
        )}
      </section>

      {isStaff && (
        <section className="card" aria-labelledby="ai-triage-heading">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "1rem", flexWrap: "wrap" }}>
            <div>
              <h2 id="ai-triage-heading">AI Ticket Triage</h2>
              <p className="muted-text">Advisory classification only. This will not change ticket status, priority, or department.</p>
            </div>
            <button type="button" className="btn btn-primary" onClick={handleRunAITriage} disabled={triageLoading}>
              {triageLoading ? "Analyzing..." : "Run AI Triage"}
            </button>
          </div>

          {triageError && (
            <div className="error-banner" role="alert" style={{ marginTop: "1rem" }}>
              {triageUnavailable
                ? "AI triage is currently unavailable. An administrator must register and activate a valid local model."
                : triageError}
            </div>
          )}

          {triageResult && (
            <div style={{ marginTop: "1rem", padding: "1rem", border: "1px solid var(--color-border)", borderRadius: "0.5rem" }}>
              <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
                <strong>AI suggestion</strong>
                <span className="muted-text">Not applied automatically</span>
              </div>
              <p><strong>Predicted intent:</strong> {triageResult.predicted_intent}</p>
              <p><strong>Confidence:</strong> {(triageResult.confidence * 100).toFixed(1)}%</p>
              <p><strong>Suggested department:</strong> {triageResult.suggested_department || "No suggestion"}</p>
              <p><strong>Model:</strong> {triageResult.model_name} · v{triageResult.model_version}</p>
              {triageResult.top_k?.length > 0 && (
                <>
                  <h3>Top candidate labels</h3>
                  <ul>
                    {triageResult.top_k.map((candidate, index) => (
                      <li key={`${candidate.label}-${index}`}>
                        {candidate.label} — {(candidate.confidence * 100).toFixed(1)}%
                      </li>
                    ))}
                  </ul>
                </>
              )}
            </div>
          )}
        </section>
      )}

      <section className="card">
        <h2>Conversation</h2>
        <MessageList messages={messages} />

        {(canSendOrdinaryReply || isStaff) && (
          <form onSubmit={handleSendMessage} style={{ marginTop: "1.25rem" }}>
            <div className="form-group">
              <label htmlFor="reply-body">
                {isStaff && (isInternalNote || isClosed) ? "Internal Note" : "Reply"}
              </label>
              <textarea
                id="reply-body"
                rows={3}
                required
                value={replyBody}
                onChange={(e) => setReplyBody(e.target.value)}
                placeholder="Write your message..."
              />
            </div>
            {isStaff && (
              <label style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginBottom: "0.75rem" }}>
                <input
                  type="checkbox"
                  checked={isInternalNote || isClosed}
                  disabled={isClosed}
                  onChange={(e) => setIsInternalNote(e.target.checked)}
                />
                Internal Note (hidden from customer)
              </label>
            )}
            <button type="submit" className="btn btn-primary" disabled={sendingMessage}>
              {sendingMessage ? "Sending..." : "Send"}
            </button>
          </form>
        )}
        {customerMustReopen && <p className="muted-text">Reopen this resolved ticket before sending another reply.</p>}
        {isClosed && !isStaff && <p className="muted-text">This ticket is closed. An administrator must reopen it before you can reply.</p>}
      </section>

      {isStaff && (
        <section className="card">
          <h2>Audit History</h2>
          {auditLogs.length === 0 ? (
            <p className="muted-text">No audit events recorded yet.</p>
          ) : (
            <div className="org-list">
              {auditLogs.map((log) => (
                <div key={log.id} className="org-item" style={{ flexDirection: "column", alignItems: "flex-start", gap: "0.25rem" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", width: "100%", flexWrap: "wrap", gap: "0.5rem" }}>
                    <strong>{log.action.replaceAll("_", " ")}</strong>
                    <span className="muted-text">{new Date(log.created_at).toLocaleString()}</span>
                  </div>
                  <div className="muted-text">By: {log.actor_name || log.actor_id}</div>
                </div>
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
}
