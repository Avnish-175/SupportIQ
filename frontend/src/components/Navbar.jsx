import { Link, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

export default function Navbar() {
  const { user, selectedOrganization, logout } = useAuth();
  const navigate = useNavigate();

  const handleLogout = () => {
    logout();
    navigate("/login");
  };

  return (
    <header className="app-header">
      <Link to="/" className="app-brand">
        SupportIQ
      </Link>
      <nav className="app-nav" aria-label="Primary">
        {user ? (
          <>
            <Link to="/">Dashboard</Link>
            <Link to="/tickets">Tickets</Link>
            {selectedOrganization?.role === "ADMIN" && (
              <>
                <Link to="/departments">Departments</Link>
                <Link to="/models">Models</Link>
              </>
            )}
            <Link to="/organizations">
              {selectedOrganization
                ? `${selectedOrganization.name} (${selectedOrganization.role})`
                : "Organizations"}
            </Link>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleLogout}
            >
              Logout
            </button>
          </>
        ) : (
          <>
            <Link to="/login">Sign In</Link>
            <Link to="/register">Register</Link>
          </>
        )}
      </nav>
    </header>
  );
}
