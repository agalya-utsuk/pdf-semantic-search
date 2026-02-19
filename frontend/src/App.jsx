import { useState } from "react";
import { apiBaseUrl, semanticSearch } from "./api";

const SAMPLE_QUESTIONS = [
  "Which manufacturers are acceptable for cable trays?",
  "What is the Material and Finish for ladder-type cable trays ?",
  "How many seismic brace arms are included per ISAT kit?",
  "In the page 3 plan view and front elevation view, what is the maximum tray load shown (PLF max)?",
  "What angle value is mentioned in the front view drawing for ISAT S360R - ROD CAPTURE BRACKET?"
];

function stripKeyIdentifiers(answerText) {
  return answerText.replace(/\s*Key identifiers:\s*.+$/i, "").trim();
}

function App() {
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [copyStatus, setCopyStatus] = useState("");
  const displayAnswer = stripKeyIdentifiers(result?.answer || "");

  async function handleSubmit(event) {
    event.preventDefault();
    if (!query.trim()) {
      setError("Please enter a query.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await semanticSearch(query.trim(), Number(topK));
      setResult(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unexpected error.");
    } finally {
      setLoading(false);
    }
  }

  async function handleCopyAnswer() {
    if (!displayAnswer) {
      return;
    }
    try {
      await navigator.clipboard.writeText(displayAnswer);
      setCopyStatus("Copied");
      setTimeout(() => setCopyStatus(""), 1800);
    } catch (_err) {
      setCopyStatus("Copy failed");
      setTimeout(() => setCopyStatus(""), 1800);
    }
  }

  return (
    <div className="app-shell">
      <main className="container">
        <header className="topbar">
          <div>
            <p className="eyebrow">Knowledge Search Workspace</p>
            <h1>PDF Semantic Search</h1>
          </div>
          <div className="api-chip">API: {apiBaseUrl}</div>
        </header>

        <section className="layout-grid">
          <section className="panel">
            <h2>Query Console</h2>
            <p className="panel-subtitle">Search your ingested project documents and inspect ranked evidence.</p>

            <form className="search-form" onSubmit={handleSubmit}>
              <label htmlFor="query">Question</label>
              <textarea
                id="query"
                rows={4}
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Ask a question about ingested PDFs..."
              />

              <div className="sample-questions">
                <p className="sample-questions-title">Sample questions</p>
                <ul className="sample-questions-list">
                  {SAMPLE_QUESTIONS.map((sampleQuestion) => (
                    <li key={sampleQuestion}>
                      <button
                        type="button"
                        className="sample-question-button"
                        onClick={() => {
                          setQuery(sampleQuestion);
                          setError("");
                        }}
                      >
                        {sampleQuestion}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>

              <label htmlFor="topK">Top K references</label>
              <input
                id="topK"
                type="number"
                min={1}
                max={100}
                value={topK}
                onChange={(event) => setTopK(event.target.value)}
              />

              <button type="submit" disabled={loading}>
                {loading ? "Searching..." : "Search Documents"}
              </button>
            </form>

            {error ? <p className="error">{error}</p> : null}
          </section>

          <section className="panel">
            <div className="results-header">
              <h2>Results</h2>
              <span className="reference-count">{result?.references?.length || 0} refs</span>
            </div>

            {result ? (
              <section className="results">
                <article className="answer-card">
                  <div className="answer-title-row">
                    <h3>Answer</h3>
                    <div className="answer-actions">
                      <button type="button" className="secondary-button" onClick={handleCopyAnswer}>
                        Copy Answer
                      </button>
                      {copyStatus ? <span className="copy-status">{copyStatus}</span> : null}
                    </div>
                  </div>
                  <p>{displayAnswer}</p>
                </article>

                <section>
                  <h3>References</h3>
                  {result.references?.length ? (
                    <ul>
                      {result.references.map((reference, index) => (
                        <li key={`${reference.chunk_id}-${reference.page_number}`}>
                          <details open={index === 0}>
                            <summary>
                              {reference.document_name} ({reference.document_type}) - Page {reference.page_number}
                            </summary>
                            <p>{reference.excerpt}</p>
                          </details>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="empty-state">No references returned.</p>
                  )}
                </section>
              </section>
            ) : (
              <p className="empty-state">Run a search to view the synthesized answer and source references.</p>
            )}
          </section>
        </section>
      </main>
    </div>
  );
}

export default App;
