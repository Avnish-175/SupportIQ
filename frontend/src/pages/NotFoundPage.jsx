import { Link } from "react-router-dom";

export default function NotFoundPage() {
  return (
    <section className="card">
      <h1>Page Not Found</h1>
      <p>The requested page does not exist.</p>
      <Link to="/">Return to Dashboard</Link>
    </section>
  );
}
