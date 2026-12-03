import { useState } from "react";

export default function DiagramView({ diagram, image }) {
  const [zoomed, setZoomed] = useState(false);

  if (!diagram && !image) return null;

  return (
    <div className="diagram-box">
      {diagram && diagram.type !== "none" && (
        <div className="diagram-meta">
          <div className="diagram-header">
            <span className="diagram-badge">
              {diagram.type === "graph"
                ? diagram.directed
                  ? "Directed Graph"
                  : "Undirected Graph"
                : diagram.type.toUpperCase()}
            </span>
          </div>
          {diagram.description && <p className="diagram-desc">{diagram.description}</p>}
          {diagram.nodes?.length > 0 && (
            <div className="diagram-row">
              <span className="diagram-label">Nodes:</span>
              <div className="chip-list">
                {diagram.nodes.map((n, i) => (
                  <span key={i} className="node-chip">
                    {n}
                  </span>
                ))}
              </div>
            </div>
          )}
          {diagram.edges?.length > 0 && (
            <div className="diagram-row">
              <span className="diagram-label">Edges:</span>
              <div className="chip-list">
                {diagram.edges.map((e, i) => (
                  <span key={i} className="edge-chip">
                    {e}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {image && (
        <div className="diagram-img-wrap">
          <img
            src={`/${image}`}
            alt="Question figure"
            className={`diagram-img ${zoomed ? "zoomed" : ""}`}
            onClick={() => setZoomed((z) => !z)}
            title="Click to toggle zoom"
          />
          <span className="img-hint">Click image to {zoomed ? "shrink" : "zoom"}</span>
        </div>
      )}
    </div>
  );
}
