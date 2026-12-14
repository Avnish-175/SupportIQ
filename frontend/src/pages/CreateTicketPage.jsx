import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { createTicket, fetchDepartments } from "../api/client";
import { useAuth } from "../context/AuthContext";

export default function CreateTicketPage() {
  const { selectedOrganization } = useAuth();
  const navigate = useNavigate();

  const [subject, setSubject] = useState("");
  const [description, setDescription] = useState("");
  const [category, setCategory] = useState("General");
  const [departmentId, setDepartmentId] = useState("");
  const [departments, setDepartments] = useState([]);
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    if (!selectedOrganization) return;
    fetchDepartments(selectedOrganization.id)
      .then(setDepartments)
      .catch(() => setDepartments([]));
  }, [selectedOrganization]);

  if (!selectedOrganization) {
    return (
      <section className="card">
        <h1>Create Ticket</h1>
        <p>
          Please <Link to="/organizations">select an organization</Link> first.
        </p>
      </section>
    );
  }

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError("");
    setSubmitting(true);
    try {
      const created = await createTicket(selectedOrganization.id, {
        subject,
        description,
        category,
        department_id: departmentId || null,
      });
      navigate(`/tickets/${created.id}`);
    } catch (err) {
      setError(err.message || "Failed to create ticket.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <section className="card" style={{ maxWidth: "640px", margin: "0 auto" }}>
      <h1>Create Support Ticket</h1>
      {error && <div className="error-banner">{error}</div>}
      <form onSubmit={handleSubmit}>
        <div className="form-group">
          <label htmlFor="ticket-subject">Subject</label>
          <input
            id="ticket-subject"
            type="text"
            required
            minLength={3}
            value={subject}
            onChange={(e) => setSubject(e.target.value)}
            placeholder="Brief summary of your issue"
          />
        </div>
        <div className="form-group">
          <label htmlFor="ticket-category">Category</label>
          <input
            id="ticket-category"
            type="text"
            required
            value={category}
            onChange={(e) => setCategory(e.target.value)}
          />
        </div>
        <div className="form-group">
          <label htmlFor="ticket-dept">Department (optional)</label>
          <select
            id="ticket-dept"
            value={departmentId}
            onChange={(e) => setDepartmentId(e.target.value)}
          >
            <option value="">Select department...</option>
            {departments.map((dept) => (
              <option key={dept.id} value={dept.id}>
                {dept.name}
              </option>
            ))}
          </select>
        </div>
        <div className="form-group">
          <label htmlFor="ticket-description">Description</label>
          <textarea
            id="ticket-description"
            rows={5}
            required
            minLength={5}
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="Describe your issue in detail..."
          />
        </div>
        <button type="submit" className="btn btn-primary" disabled={submitting}>
          {submitting ? "Submitting..." : "Submit Ticket"}
        </button>
      </form>
    </section>
  );
}
