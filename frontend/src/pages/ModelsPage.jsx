import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  activateModelVersion,
  deactivateModelVersion,
  fetchModelVersions,
  registerModelVersion,
} from "../api/client";
import { useAuth } from "../context/AuthContext";

export default function ModelsPage() {
  const { selectedOrganization } = useAuth();
  const [models, setModels] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const [modelName, setModelName] = useState("");
  const [architecture, setArchitecture] = useState("distilbert_lora");
  const [version, setVersion] = useState("");
  const [artifactSubpath, setArtifactSubpath] = useState("");
  const [labelField, setLabelField] = useState("intent_label");

  const loadModels = useCallback(async () => {
    if (!selectedOrganization) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setError("");
    try {
      const data = await fetchModelVersions(selectedOrganization.id);
      setModels(data);
    } catch (err) {
      setError(err.message || "Failed to load model versions.");
    } finally {
      setLoading(false);
    }
  }, [selectedOrganization]);

  useEffect(() => {
    loadModels();
  }, [loadModels]);

  if (!selectedOrganization) {
    return (
      <section className="card">
        <h1>Model Management</h1>
        <p>
          Please <Link to="/organizations">select an organization</Link> first.
        </p>
      </section>
    );
  }

  if (selectedOrganization.role !== "ADMIN") {
    return (
      <section className="card">
        <h1>Model Management</h1>
        <p>Administrator access is required to manage AI models.</p>
      </section>
    );
  }

  const handleRegister = async (event) => {
    event.preventDefault();
    if (submitting) return;
    setError("");
    setSubmitting(true);
    try {
      await registerModelVersion(selectedOrganization.id, {
        model_name: modelName,
        architecture,
        version,
        artifact_subpath: artifactSubpath,
        label_field: labelField,
      });
      setModelName("");
      setVersion("");
      setArtifactSubpath("");
      await loadModels();
    } catch (err) {
      setError(err.message || "Failed to register model version.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleActivate = async (model) => {
    const confirmed = window.confirm(
      `Activate ${model.model_name} (${model.version}) for ${model.label_field}?`
    );
    if (!confirmed) return;
    setError("");
    try {
      await activateModelVersion(selectedOrganization.id, model.id);
      await loadModels();
    } catch (err) {
      setError(err.message || "Failed to activate model version.");
    }
  };

  const handleDeactivate = async (model) => {
    setError("");
    try {
      await deactivateModelVersion(selectedOrganization.id, model.id);
      await loadModels();
    } catch (err) {
      setError(err.message || "Failed to deactivate model version.");
    }
  };

  return (
    <div style={{ display: "grid", gap: "1.5rem" }}>
      <section className="card">
        <h1>AI Model Management</h1>
        {error && <div className="error-banner">{error}</div>}
        {loading ? (
          <p>Loading model versions...</p>
        ) : models.length === 0 ? (
          <p style={{ color: "var(--color-text-muted)" }}>
            No model versions registered yet.
          </p>
        ) : (
          <div className="org-list">
            {models.map((m) => (
              <div key={m.id} className="org-item">
                <div>
                  <strong>{m.model_name}</strong> ({m.architecture}) — v{m.version}
                  <div style={{ fontSize: "0.8125rem", color: "var(--color-text-muted)" }}>
                    Task: {m.label_field} · Status:{" "}
                    <strong>{m.is_active ? "Active" : "Inactive"}</strong> · Created:{" "}
                    {new Date(m.created_at).toLocaleString()}
                  </div>
                </div>
                {m.is_active ? (
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => handleDeactivate(m)}
                  >
                    Deactivate
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() => handleActivate(m)}
                  >
                    Activate
                  </button>
                )}
              </div>
            ))}
          </div>
        )}
      </section>

      <section className="card">
        <h2>Register Model Version</h2>
        <form onSubmit={handleRegister}>
          <div className="form-group">
            <label htmlFor="mv-name">Model Name</label>
            <input
              id="mv-name"
              type="text"
              required
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
              placeholder="supportiq-distilbert-lora"
            />
          </div>
          <div className="form-group">
            <label htmlFor="mv-arch">Architecture</label>
            <select
              id="mv-arch"
              value={architecture}
              onChange={(e) => setArchitecture(e.target.value)}
            >
              <option value="baseline">baseline</option>
              <option value="custom_transformer">custom_transformer</option>
              <option value="distilbert">distilbert</option>
              <option value="distilbert_lora">distilbert_lora</option>
            </select>
          </div>
          <div className="form-group">
            <label htmlFor="mv-version">Version</label>
            <input
              id="mv-version"
              type="text"
              required
              value={version}
              onChange={(e) => setVersion(e.target.value)}
              placeholder="1.0.0"
            />
          </div>
          <div className="form-group">
            <label htmlFor="mv-subpath">Artifact Subdirectory</label>
            <input
              id="mv-subpath"
              type="text"
              required
              value={artifactSubpath}
              onChange={(e) => setArtifactSubpath(e.target.value)}
              placeholder="distilbert_lora"
            />
          </div>
          <div className="form-group">
            <label htmlFor="mv-task">Prediction Task</label>
            <input
              id="mv-task"
              type="text"
              required
              value={labelField}
              onChange={(e) => setLabelField(e.target.value)}
            />
          </div>
          <button type="submit" className="btn btn-primary" disabled={submitting}>
            {submitting ? "Registering..." : "Register Model"}
          </button>
        </form>
      </section>
    </div>
  );
}
