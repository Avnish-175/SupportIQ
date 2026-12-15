import { Link, NavLink, useNavigate } from "react-router-dom";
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
            <NavLink to="/" end>
              Dashboard
            </NavLink>
            <NavLink to="/tickets">Tickets</NavLink>
            {selectedOrganization?.role === "ADMIN" && (
              <>
                <NavLink to="/departments">Departments</NavLink>
                <NavLink to="/models">Models</NavLink>
              </>
            )}
            <NavLink to="/organizations">
              {selectedOrganization
                ? `${selectedOrganization.name} (${selectedOrganization.role})`
                : "Organizations"}
            </NavLink>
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
            <NavLink to="/login">Sign In</NavLink>
            <NavLink to="/register">Register</NavLink>
          </>
        )}
      </nav>
    </header>
  );
}
