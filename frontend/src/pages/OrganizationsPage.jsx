import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  addOrganizationAgent,
  createOrganization,
  fetchOrganizationMembers,
  updateOrganization,
} from "../api/client";
import { useAuth } from "../context/AuthContext";

export default function OrganizationsPage() {
  const {
    organizations,
    selectedOrganization,
    selectOrganization,
    refreshOrganizations,
  } = useAuth();
  const navigate = useNavigate();

  const [name, setName] = useState("");
  const [slug, setSlug] = useState("");
  const [description, setDescription] = useState("");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const [editName, setEditName] = useState("");
  const [editDesc, setEditDesc] = useState("");
  const [members, setMembers] = useState([]);
  const [agentEmail, setAgentEmail] = useState("");
  const [adminStatus, setAdminStatus] = useState("");

  const isSelectedAdmin = selectedOrganization?.role === "ADMIN";

  const loadMembers = useCallback(async () => {
    if (!selectedOrganization || !isSelectedAdmin) {
      setMembers([]);
      return;
    }
    try {
      const data = await fetchOrganizationMembers(selectedOrganization.id);
      setMembers(data);
    } catch {
      setMembers([]);
    }
  }, [selectedOrganization, isSelectedAdmin]);

  useEffect(() => {
    if (selectedOrganization) {
      setEditName(selectedOrganization.name || "");
      setEditDesc(selectedOrganization.description || "");
    }
    loadMembers();
  }, [selectedOrganization, loadMembers]);

  const handleCreate = async (event) => {
    event.preventDefault();
    if (submitting) return;
    setError("");
    setSubmitting(true);
    try {
      const created = await createOrganization({
        name,
        slug: slug.trim() || null,
        description: description.trim() || null,
      });
      await refreshOrganizations();
      selectOrganization(created.id);
      setName("");
      setSlug("");
      setDescription("");
      navigate("/");
    } catch (err) {
      setError(err.message || "Failed to create organization.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleUpdateOrg = async (event) => {
    event.preventDefault();
    if (!selectedOrganization || submitting) return;
    setError("");
    setAdminStatus("");
    setSubmitting(true);
    try {
      await updateOrganization(selectedOrganization.id, {
        name: editName,
        description: editDesc.trim() || null,
      });
      await refreshOrganizations();
      setAdminStatus("Organization details updated.");
    } catch (err) {
      setError(err.message || "Failed to update organization.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleAddAgent = async (event) => {
    event.preventDefault();
    if (!selectedOrganization || submitting) return;
    setError("");
    setAdminStatus("");
    setSubmitting(true);
    try {
      await addOrganizationAgent(selectedOrganization.id, { email: agentEmail });
      setAgentEmail("");
      setAdminStatus("Agent added to organization.");
      await loadMembers();
    } catch (err) {
      setError(err.message || "Failed to add agent.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleSelect = (orgId) => {
    selectOrganization(orgId);
    navigate("/");
  };

  return (
    <div style={{ display: "grid", gap: "1.5rem" }}>
      <section className="card">
        <h1>Select Organization</h1>
        {organizations.length === 0 ? (
          <p>You do not belong to any organizations yet. Create one below.</p>
        ) : (
          <div className="org-list">
            {organizations.map((org) => (
              <div key={org.id} className="org-item">
                <div>
                  <strong>{org.name}</strong> ({org.slug}) — Role: {org.role}
                </div>
                <button
                  type="button"
                  className={
                    selectedOrganization?.id === org.id
                      ? "btn btn-primary"
                      : "btn btn-secondary"
                  }
                  onClick={() => handleSelect(org.id)}
                >
                  {selectedOrganization?.id === org.id ? "Selected" : "Select"}
                </button>
              </div>
            ))}
          </div>
        )}
      </section>

      {isSelectedAdmin && (
        <>
          <section className="card">
            <h2>Manage {selectedOrganization.name}</h2>
            {adminStatus && <p style={{ color: "var(--color-success)" }}>{adminStatus}</p>}
            {error && <div className="error-banner">{error}</div>}
            <form onSubmit={handleUpdateOrg}>
              <div className="form-group">
                <label htmlFor="edit-org-name">Organization Name</label>
                <input
                  id="edit-org-name"
                  type="text"
                  required
                  minLength={2}
                  value={editName}
                  onChange={(e) => setEditName(e.target.value)}
                />
              </div>
              <div className="form-group">
                <label htmlFor="edit-org-desc">Description</label>
                <textarea
                  id="edit-org-desc"
                  rows={2}
                  value={editDesc}
                  onChange={(e) => setEditDesc(e.target.value)}
                />
              </div>
              <button type="submit" className="btn btn-primary" disabled={submitting}>
                {submitting ? "Saving..." : "Save Changes"}
              </button>
            </form>
          </section>

          <section className="card">
            <h2>Organization Members & Agents</h2>
            <form onSubmit={handleAddAgent} style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", marginBottom: "1rem" }}>
              <input
                type="email"
                required
                value={agentEmail}
                onChange={(e) => setAgentEmail(e.target.value)}
                placeholder="Existing user email to add as AGENT"
                aria-label="Agent email"
                style={{ flex: 1, minWidth: "220px" }}
              />
              <button type="submit" className="btn btn-primary" disabled={submitting}>
                {submitting ? "Adding..." : "Add Agent"}
              </button>
            </form>
            {members.length === 0 ? (
              <p className="muted-text">No members found.</p>
            ) : (
              <div className="org-list">
                {members.map((m) => (
                  <div key={m.membership_id} className="org-item">
                    <div>
                      <strong>{m.full_name}</strong> ({m.email})
                    </div>
                    <span>{m.role}</span>
                  </div>
                ))}
              </div>
            )}
          </section>
        </>
      )}

      <section className="card">
        <h2>Create Organization</h2>
        {error && !isSelectedAdmin && <div className="error-banner">{error}</div>}
        <form onSubmit={handleCreate}>
          <div className="form-group">
            <label htmlFor="org-name">Organization Name</label>
            <input
              id="org-name"
              type="text"
              required
              minLength={2}
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Acme Support"
            />
          </div>
          <div className="form-group">
            <label htmlFor="org-slug">Slug (optional)</label>
            <input
              id="org-slug"
              type="text"
              value={slug}
              onChange={(e) => setSlug(e.target.value)}
              placeholder="acme-support"
            />
          </div>
          <div className="form-group">
            <label htmlFor="org-desc">Description (optional)</label>
            <textarea
              id="org-desc"
              rows={2}
              value={description}
              onChange={(e) => setDescription(e.target.value)}
            />
          </div>
          <button type="submit" className="btn btn-primary" disabled={submitting}>
            {submitting ? "Creating..." : "Create Organization"}
          </button>
        </form>
      </section>
    </div>
  );
}
