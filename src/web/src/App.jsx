import { useEffect, useRef, useState } from "react";

const SOURCE_TYPES = [
  { value: "", label: "All sources" },
  { value: "cfr_xml", label: "29 CFR regulations" },
  { value: "pdf", label: "OSHA publications" },
];

const EXAMPLES = [
  "When is lockout/tagout retraining required?",
  "What fall protection is required at 6 feet in construction?",
  "How often must fire extinguishers be inspected?",
];

async function searchOsha(query, sourceType) {
  const params = new URLSearchParams({ query, top: "5" });
  if (sourceType) params.set("source_type", sourceType);
  const res = await fetch(`/search?${params}`);
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`Search failed (${res.status}): ${body.slice(0, 300)}`);
  }
  return res.json();
}

function pageLabel(s) {
  if (!s.page) return null;
  return s.page_end && s.page_end !== s.page ? `pp. ${s.page}–${s.page_end}` : `p. ${s.page}`;
}

// Turn "[1]" / "[2][3]" citations in the answer into links to the matching source card.
function AnswerText({ text, msgId }) {
  const parts = text.split(/(\[\d+\])/g);
  return (
    <p className="answer">
      {parts.map((part, i) => {
        const m = part.match(/^\[(\d+)\]$/);
        return m ? (
          <a key={i} className="cite" href={`#src-${msgId}-${m[1]}`}>
            {m[1]}
          </a>
        ) : (
          part
        );
      })}
    </p>
  );
}

function Sources({ sources, msgId }) {
  if (!sources.length) return null;
  return (
    <details className="sources">
      <summary>{sources.length} sources</summary>
      <ol>
        {sources.map((s) => (
          <li key={s.n} id={`src-${msgId}-${s.n}`}>
            <div className="src-head">
              <span className="src-n">{s.n}</span>
              <span className="src-title">{s.doc_title}</span>
              {pageLabel(s) && <span className="src-page">{pageLabel(s)}</span>}
            </div>
            {s.section_path && <div className="src-path">{s.section_path}</div>}
            <p className="src-snippet">{s.content.length > 400 ? `${s.content.slice(0, 400)}…` : s.content}</p>
          </li>
        ))}
      </ol>
    </details>
  );
}

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [sourceType, setSourceType] = useState("");
  const [loading, setLoading] = useState(false);
  const endRef = useRef(null);
  const nextId = useRef(1);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function send(query) {
    query = query.trim();
    if (!query || loading) return;
    setInput("");
    setMessages((m) => [...m, { id: nextId.current++, role: "user", text: query }]);
    setLoading(true);
    try {
      const { answer, sources } = await searchOsha(query, sourceType);
      setMessages((m) => [...m, { id: nextId.current++, role: "assistant", text: answer, sources }]);
    } catch (err) {
      setMessages((m) => [...m, { id: nextId.current++, role: "error", text: err.message }]);
    } finally {
      setLoading(false);
    }
  }

  function onKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send(input);
    }
  }

  return (
    <div className="app">
      <header>
        <h1>OSHA Chat</h1>
        <select value={sourceType} onChange={(e) => setSourceType(e.target.value)} aria-label="Source filter">
          {SOURCE_TYPES.map((t) => (
            <option key={t.value} value={t.value}>
              {t.label}
            </option>
          ))}
        </select>
      </header>

      <main className="messages">
        {messages.length === 0 && (
          <div className="empty">
            <p>Ask a question about OSHA standards and guidance.</p>
            <div className="examples">
              {EXAMPLES.map((q) => (
                <button key={q} onClick={() => send(q)}>
                  {q}
                </button>
              ))}
            </div>
          </div>
        )}
        {messages.map((m) => (
          <div key={m.id} className={`msg ${m.role}`}>
            {m.role === "assistant" ? (
              <>
                <AnswerText text={m.text} msgId={m.id} />
                <Sources sources={m.sources} msgId={m.id} />
              </>
            ) : (
              <p>{m.text}</p>
            )}
          </div>
        ))}
        {loading && <div className="msg assistant typing">Searching OSHA documents…</div>}
        <div ref={endRef} />
      </main>

      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          send(input);
        }}
      >
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={onKeyDown}
          placeholder="Ask about an OSHA requirement…"
          rows={1}
        />
        <button type="submit" disabled={loading || !input.trim()}>
          Send
        </button>
      </form>
    </div>
  );
}
