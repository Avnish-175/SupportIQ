import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { createOrganization } from "../api/client";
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

  const handleCreate = async (event) => {
    event.preventDefault();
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

      <section className="card">
        <h2>Create Organization</h2>
        {error && <div className="error-banner">{error}</div>}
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
