import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  createDepartment,
  fetchDepartments,
  updateDepartment,
} from "../api/client";
import { useAuth } from "../context/AuthContext";

export default function DepartmentsPage() {
  const { selectedOrganization } = useAuth();
  const [departments, setDepartments] = useState([]);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [editingId, setEditingId] = useState(null);
  const [editName, setEditName] = useState("");
  const [editDescription, setEditDescription] = useState("");
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  const loadDepartments = useCallback(async () => {
    if (!selectedOrganization) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setError("");
    try {
      const data = await fetchDepartments(selectedOrganization.id);
      setDepartments(data);
    } catch (err) {
      setError(err.message || "Failed to load departments.");
    } finally {
      setLoading(false);
    }
  }, [selectedOrganization]);

  useEffect(() => {
    loadDepartments();
  }, [loadDepartments]);

  if (!selectedOrganization) {
    return (
      <section className="card">
        <h1>Departments</h1>
        <p>
          Please <Link to="/organizations">select an organization</Link> first.
        </p>
      </section>
    );
  }

  const handleCreate = async (event) => {
    event.preventDefault();
    if (submitting) return;
    setError("");
    setSubmitting(true);
    try {
      await createDepartment(selectedOrganization.id, {
        name,
        description: description.trim() || null,
      });
      setName("");
      setDescription("");
      await loadDepartments();
    } catch (err) {
      setError(err.message || "Failed to create department.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleToggleActive = async (dept) => {
    setError("");
    try {
      await updateDepartment(selectedOrganization.id, dept.id, {
        is_active: !dept.is_active,
      });
      await loadDepartments();
    } catch (err) {
      setError(err.message || "Failed to update department.");
    }
  };

  const startEdit = (dept) => {
    setEditingId(dept.id);
    setEditName(dept.name);
    setEditDescription(dept.description || "");
  };

  const handleSaveEdit = async (event) => {
    event.preventDefault();
    if (!editingId || submitting) return;
    setError("");
    setSubmitting(true);
    try {
      await updateDepartment(selectedOrganization.id, editingId, {
        name: editName,
        description: editDescription.trim() || null,
      });
      setEditingId(null);
      await loadDepartments();
    } catch (err) {
      setError(err.message || "Failed to update department.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div style={{ display: "grid", gap: "1.5rem" }}>
      <section className="card">
        <h1>Department Management</h1>
        {error && <div className="error-banner">{error}</div>}
        {loading ? (
          <p>Loading departments...</p>
        ) : departments.length === 0 ? (
          <p className="muted-text">No departments configured yet.</p>
        ) : (
          <div className="org-list">
            {departments.map((dept) => (
              <div key={dept.id} className="org-item" style={{ flexWrap: "wrap", gap: "0.75rem" }}>
                {editingId === dept.id ? (
                  <form onSubmit={handleSaveEdit} style={{ width: "100%", display: "grid", gap: "0.5rem" }}>
                    <input
                      type="text"
                      required
                      minLength={2}
                      value={editName}
                      onChange={(e) => setEditName(e.target.value)}
                      aria-label="Edit department name"
                    />
                    <textarea
                      rows={2}
                      value={editDescription}
                      onChange={(e) => setEditDescription(e.target.value)}
                      aria-label="Edit department description"
                    />
                    <div style={{ display: "flex", gap: "0.5rem" }}>
                      <button type="submit" className="btn btn-primary" disabled={submitting}>
                        {submitting ? "Saving..." : "Save"}
                      </button>
                      <button
                        type="button"
                        className="btn btn-secondary"
                        onClick={() => setEditingId(null)}
                      >
                        Cancel
                      </button>
                    </div>
                  </form>
                ) : (
                  <>
                    <div>
                      <strong>{dept.name}</strong> —{" "}
                      {dept.is_active ? "Active" : "Inactive"}
                      {dept.description && (
                        <div style={{ fontSize: "0.8125rem", color: "var(--color-text-muted)" }}>
                          {dept.description}
                        </div>
                      )}
                    </div>
                    {selectedOrganization.role === "ADMIN" && (
                      <div style={{ display: "flex", gap: "0.5rem" }}>
                        <button
                          type="button"
                          className="btn btn-secondary"
                          onClick={() => startEdit(dept)}
                        >
                          Edit
                        </button>
                        <button
                          type="button"
                          className="btn btn-secondary"
                          onClick={() => handleToggleActive(dept)}
                        >
                          {dept.is_active ? "Deactivate" : "Activate"}
                        </button>
                      </div>
                    )}
                  </>
                )}
              </div>
            ))}
          </div>
        )}
      </section>

      {selectedOrganization.role === "ADMIN" && (
        <section className="card">
          <h2>Create Department</h2>
          <form onSubmit={handleCreate}>
            <div className="form-group">
              <label htmlFor="dept-name">Name</label>
              <input
                id="dept-name"
                type="text"
                required
                minLength={2}
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
            </div>
            <div className="form-group">
              <label htmlFor="dept-desc">Description (optional)</label>
              <textarea
                id="dept-desc"
                rows={2}
                value={description}
                onChange={(e) => setDescription(e.target.value)}
              />
            </div>
            <button type="submit" className="btn btn-primary" disabled={submitting}>
              {submitting ? "Creating..." : "Create Department"}
            </button>
          </form>
        </section>
      )}
    </div>
  );
}
