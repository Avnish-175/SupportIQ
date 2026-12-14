const PRIORITY_COLORS = {
  LOW: { bg: "#f1f5f9", text: "#475569" },
  MEDIUM: { bg: "#e0f2fe", text: "#0369a1" },
  HIGH: { bg: "#ffedd5", text: "#c2410c" },
  URGENT: { bg: "#fee2e2", text: "#b91c1c" },
};

export default function PriorityBadge({ priority }) {
  const style = PRIORITY_COLORS[priority] || PRIORITY_COLORS.MEDIUM;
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
      {priority}
    </span>
  );
}
