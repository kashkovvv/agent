import { useEffect, useId, useRef, useState } from "react";
import { ChevronDown, Check } from "lucide-react";

export function ModelPicker({
  label,
  value,
  models,
  select,
}: {
  label: string;
  value: string;
  models: string[];
  select: (v: string) => void;
}) {
  const [active, setActive] = useState(false),
    [query, filter] = useState(""),
    [index, move] = useState(0);
  const id = useId(),
    input = useRef<HTMLInputElement>(null);
  const options = models.filter((m) =>
    m.toLowerCase().includes(query.toLowerCase()),
  );
  const custom = query.trim();
  if (custom && !options.includes(custom) && /^[\w.:/-]{1,150}$/.test(custom))
    options.push(custom);
  useEffect(() => {
    if (active)
      document.getElementById(id + index)?.scrollIntoView({ block: "nearest" });
  }, [index, active, id]);
  function show() {
    filter("");
    move(Math.max(0, models.indexOf(value)));
    setActive(true);
  }
  function choose(m: string) {
    select(m);
    setActive(false);
    input.current?.blur();
  }
  return (
    <div
      className="picker"
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget)) setActive(false);
      }}
    >
      <label htmlFor={id}>{label}</label>
      <div className="pickField">
        <input
          id={id}
          role="combobox"
          ref={input}
          autoComplete="off"
          aria-expanded={active}
          aria-controls={id + "list"}
          aria-activedescendant={
            active && options[index] ? id + index : undefined
          }
          value={active ? query : value}
          placeholder={value || "Поиск или ID модели"}
          onFocus={show}
          onClick={() => {
            if (!active) show();
          }}
          onChange={(e) => {
            filter(e.target.value);
            move(0);
            setActive(true);
          }}
          onKeyDown={(e) => {
            if (e.key === "Escape" && active) {
              e.preventDefault();
              e.stopPropagation();
              setActive(false);
            } else if (["ArrowDown", "ArrowUp"].includes(e.key)) {
              e.preventDefault();
              if (!active) show();
              else
                move(
                  (index + (e.key === "ArrowDown" ? 1 : -1) + options.length) %
                    Math.max(1, options.length),
                );
            } else if (e.key === "Enter" && active) {
              e.preventDefault();
              if (options[index]) choose(options[index]);
            }
          }}
        />
        <ChevronDown />
      </div>
      {active && (
        <div
          className="options"
          id={id + "list"}
          role="listbox"
          aria-label={label}
        >
          {!options.length && <p>Введите допустимый ID модели</p>}
          {options.map((m, i) => (
            <button
              type="button"
              key={m}
              role="option"
              aria-selected={value === m}
              tabIndex={-1}
              id={id + i}
              className={index === i ? "highlight" : ""}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => choose(m)}
            >
              {m}
              {!models.includes(m) ? " · свой ID" : ""}
              {value === m && <Check className="push" />}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
