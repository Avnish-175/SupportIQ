import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { registerCustomerForOrganization, setAuthToken } from "../api/client";

export default function CustomerRegisterPage() {
  const { slug } = useParams();
  const navigate = useNavigate();
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (event) => {
    event.preventDefault();
    if (submitting) return;
    setError("");
    setSubmitting(true);
    try {
      const data = await registerCustomerForOrganization(slug, {
        full_name: fullName,
        email,
        password,
      });
      setAuthToken(data.access_token);
      navigate("/organizations");
      window.location.reload();
    } catch (err) {
      setError(err.message || "Unable to complete customer registration.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <section className="card auth-card">
      <h1>Customer Registration</h1>
      <p className="muted-text">Organization: {slug}</p>
      {error && <div className="error-banner">{error}</div>}
      <form onSubmit={handleSubmit}>
        <div className="form-group">
          <label htmlFor="cust-name">Full Name</label>
          <input
            id="cust-name"
            type="text"
            required
            minLength={2}
            value={fullName}
            onChange={(e) => setFullName(e.target.value)}
          />
        </div>
        <div className="form-group">
          <label htmlFor="cust-email">Email</label>
          <input
            id="cust-email"
            type="email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
          />
        </div>
        <div className="form-group">
          <label htmlFor="cust-password">Password (min 8 characters)</label>
          <input
            id="cust-password"
            type="password"
            required
            minLength={8}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
        </div>
        <button type="submit" className="btn btn-primary" disabled={submitting}>
          {submitting ? "Registering..." : "Register as Customer"}
        </button>
      </form>
      <p>
        Already registered? <Link to="/login">Sign In</Link>
      </p>
    </section>
  );
}
