import { useEffect, useState } from "react";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

export default function App() {
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      content: "I am running on top of a local GPT-2 style model. Ask me something short and concrete.",
    },
  ]);
  const [draft, setDraft] = useState("");
  const [systemPrompt, setSystemPrompt] = useState("You are a helpful assistant.");
  const [temperature, setTemperature] = useState(0.4);
  const [topK, setTopK] = useState(20);
  const [maxNewTokens, setMaxNewTokens] = useState(120);
  const [loading, setLoading] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState("");
  const [health, setHealth] = useState(null);

  useEffect(() => {
    async function fetchHealth() {
      try {
        const response = await fetch(`${API_BASE_URL}/health`);
        if (!response.ok) {
          throw new Error(`Health check failed with status ${response.status}`);
        }
        const data = await response.json();
        setHealth(data);
      } catch (healthError) {
        setError(healthError.message);
      }
    }

    fetchHealth();
  }, []);

  async function handleSend(event) {
    event.preventDefault();
    const trimmed = draft.trim();
    if (!trimmed || loading) {
      return;
    }

    const nextMessages = [...messages, { role: "user", content: trimmed }];
    setMessages(nextMessages);
    setDraft("");
    setLoading(true);
    setStreaming(false);
    setError("");

    try {
      const response = await fetch(`${API_BASE_URL}/chat/stream`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          messages: nextMessages,
          system_prompt: systemPrompt,
          temperature: Number(temperature),
          top_k: Number(topK),
          max_new_tokens: Number(maxNewTokens),
        }),
      });

      if (!response.ok) {
        throw new Error(`Request failed with status ${response.status}`);
      }

      if (!response.body) {
        throw new Error("Streaming response body is not available.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let accumulated = "";

      setMessages([...nextMessages, { role: "assistant", content: "" }]);
      setStreaming(true);

      while (true) {
        const { value, done } = await reader.read();
        if (done) {
          break;
        }

        accumulated += decoder.decode(value, { stream: true });
        setMessages([...nextMessages, { role: "assistant", content: accumulated }]);
      }

      accumulated += decoder.decode();
      setMessages([...nextMessages, { role: "assistant", content: accumulated || "(empty reply)" }]);
      setHealth((current) => current ? { ...current } : current);
    } catch (requestError) {
      setError(requestError.message);
      setMessages(messages);
    } finally {
      setLoading(false);
      setStreaming(false);
    }
  }

  function handleReset() {
    setMessages([
      {
        role: "assistant",
        content: "Conversation cleared. Ask the model something new.",
      },
    ]);
    setStreaming(false);
    setError("");
  }

  return (
    <main className="page-shell">
      <section className="hero-panel">
        <p className="eyebrow">Local GPT-2 Chat</p>
        <h1>Chat UI plus instruction-style prompting.</h1>
        <p className="hero-copy">
          This interface keeps conversation history and sends a chat template to the backend so the model behaves
          more like an assistant instead of raw text continuation.
        </p>
        <p className="status-line">
          Device: <strong>{health?.device ?? "unknown"}</strong> | Model: <strong>{health?.source ?? "unknown"}</strong>
        </p>
      </section>

      <section className="workspace">
        <aside className="controls">
          <label>
            System Prompt
            <textarea value={systemPrompt} onChange={(event) => setSystemPrompt(event.target.value)} rows={5} />
          </label>

          <div className="grid">
            <label>
              Temperature
              <input
                type="number"
                min="0"
                max="5"
                step="0.1"
                value={temperature}
                onChange={(event) => setTemperature(event.target.value)}
              />
            </label>

            <label>
              Top-K
              <input
                type="number"
                min="1"
                max="50257"
                step="1"
                value={topK}
                onChange={(event) => setTopK(event.target.value)}
              />
            </label>

            <label>
              Max New Tokens
              <input
                type="number"
                min="1"
                max="512"
                step="1"
                value={maxNewTokens}
                onChange={(event) => setMaxNewTokens(event.target.value)}
              />
            </label>
          </div>

          <button type="button" onClick={handleReset}>
            Clear Chat
          </button>
        </aside>

        <section className="chat-panel">
          <div className="message-list">
            {messages.map((message, index) => (
              <article key={`${message.role}-${index}`} className={`message-card ${message.role}`}>
                <p className="message-role">{message.role}</p>
                <p className="message-body">{message.content}</p>
              </article>
            ))}
            {loading && !streaming ? (
              <article className="message-card assistant pending">
                <p className="message-role">assistant</p>
                <p className="message-body">Generating...</p>
              </article>
            ) : null}
          </div>

          <form className="composer" onSubmit={handleSend}>
            <textarea
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              rows={4}
              placeholder="Ask a short question or give a direct instruction."
            />
            <div className="composer-row">
              {error ? <span className="error-text">{error}</span> : <span className="hint-text">Backend: {API_BASE_URL}</span>}
              <button type="submit" disabled={loading}>
                {loading ? "Waiting..." : "Send"}
              </button>
            </div>
          </form>
        </section>
      </section>
    </main>
  );
}
