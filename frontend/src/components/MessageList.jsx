export default function MessageList({ messages }) {
  if (messages.length === 0) {
    return <p style={{ color: "var(--color-text-muted)" }}>No messages yet.</p>;
  }

  return (
    <div style={{ display: "grid", gap: "0.75rem" }}>
      {messages.map((msg) => {
        const isInternal = msg.message_type === "INTERNAL_NOTE";
        return (
          <div
            key={msg.id}
            style={{
              padding: "0.875rem",
              borderRadius: "var(--radius-sm)",
              border: "1px solid var(--color-border)",
              backgroundColor: isInternal ? "#fefce8" : "var(--color-bg)",
            }}
          >
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                fontSize: "0.8125rem",
                color: "var(--color-text-muted)",
                marginBottom: "0.375rem",
              }}
            >
              <strong>
                {msg.sender_name || "User"} ({msg.message_type.replaceAll("_", " ")})
              </strong>
              <span>{new Date(msg.created_at).toLocaleString()}</span>
            </div>
            <p style={{ margin: 0, whiteSpace: "pre-wrap" }}>{msg.body}</p>
          </div>
        );
      })}
    </div>
  );
}
