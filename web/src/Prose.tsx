import { memo, useEffect, useRef, useState, type ComponentProps } from "react";
import Markdown from "react-markdown";
import gfm from "remark-gfm";
import highlight from "rehype-highlight";
import { Copier } from "./Output";

function Code({ children }: ComponentProps<"pre">) {
  const pre = useRef<HTMLPreElement>(null);
  const [lang, setLang] = useState("");
  useEffect(() => {
    setLang(
      pre.current?.firstElementChild?.className.match(
        /language-([\w+-]+)/,
      )?.[1] ?? "Код",
    );
  }, [children]);
  return (
    <div className="code">
      <div className="row spread">
        <span>{lang}</span>
        <Copier
          label="Копировать"
          read={() => pre.current?.textContent || ""}
        />
      </div>
      <pre ref={pre}>{children}</pre>
    </div>
  );
}
const components = {
  pre: Code,
  img: () => null,
  a: ({ href, children }: ComponentProps<"a">) => (
    <a href={href} target="_blank" rel="noopener noreferrer">
      {children}
    </a>
  ),
  table: ({ children }: ComponentProps<"table">) => (
    <div className="table">
      <table>{children}</table>
    </div>
  ),
};
export default memo(function Prose({ text }: { text: string }) {
  return (
    <Markdown
      remarkPlugins={[gfm]}
      rehypePlugins={[highlight]}
      components={components}
    >
      {text}
    </Markdown>
  );
});
