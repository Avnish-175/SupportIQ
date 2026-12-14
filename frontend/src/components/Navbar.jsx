import { Link } from "react-router-dom";

export default function Navbar() {
  return (
    <header className="app-header">
      <Link to="/" className="app-brand">
        SupportIQ
      </Link>
      <nav className="app-nav" aria-label="Primary">
        <Link to="/">Dashboard</Link>
      </nav>
    </header>
  );
}
