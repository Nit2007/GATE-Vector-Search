import katex from "katex";
import "katex/dist/katex.min.css";

const MATH_RE = /(\$\$[\s\S]+?\$\$|\$[^$\n]+?\$)/g;

export default function MathText({ text }) {
  if (!text) return null;
  const parts = String(text).split(MATH_RE);
  return (
    <span className="math-text">
      {parts.map((part, i) => {
        if (part.startsWith("$$") && part.endsWith("$$") && part.length > 4) {
          const html = katex.renderToString(part.slice(2, -2), {
            displayMode: true,
            throwOnError: false,
          });
          return <span key={i} className="math-block" dangerouslySetInnerHTML={{ __html: html }} />;
        }
        if (part.startsWith("$") && part.endsWith("$") && part.length > 2) {
          const html = katex.renderToString(part.slice(1, -1), {
            displayMode: false,
            throwOnError: false,
          });
          return <span key={i} dangerouslySetInnerHTML={{ __html: html }} />;
        }
        return <span key={i}>{part}</span>;
      })}
    </span>
  );
}
