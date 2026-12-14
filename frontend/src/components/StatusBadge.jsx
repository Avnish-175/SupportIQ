const STATUS_COLORS = {
  OPEN: { bg: "#dbeafe", text: "#1e40af" },
  IN_PROGRESS: { bg: "#fef3c7", text: "#92400e" },
  WAITING_FOR_CUSTOMER: { bg: "#ede9fe", text: "#5b21b6" },
  RESOLVED: { bg: "#dcfce7", text: "#166534" },
  CLOSED: { bg: "#e2e8f0", text: "#334155" },
};

export default function StatusBadge({ status }) {
  const style = STATUS_COLORS[status] || STATUS_COLORS.OPEN;
  return (
    <span
      style={{
        backgroundColor: style.bg,
        color: style.text,
        padding: "0.2rem 0.5rem",
        borderRadius: "999px",
        fontSize: "0.75rem",
        fontWeight: 600,
      }}
    >
      {status?.replaceAll("_", " ")}
    </span>
  );
}
