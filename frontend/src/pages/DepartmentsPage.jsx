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
  const [loading, setLoading] = useState(true);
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
    setError("");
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

  return (
    <div style={{ display: "grid", gap: "1.5rem" }}>
      <section className="card">
        <h1>Department Management</h1>
        {error && <div className="error-banner">{error}</div>}
        {loading ? (
          <p>Loading departments...</p>
        ) : (
          <div className="org-list">
            {departments.map((dept) => (
              <div key={dept.id} className="org-item">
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
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => handleToggleActive(dept)}
                  >
                    {dept.is_active ? "Deactivate" : "Activate"}
                  </button>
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
            <button type="submit" className="btn btn-primary">
              Create Department
            </button>
          </form>
        </section>
      )}
    </div>
  );
}
