import { useEffect, useRef, useState, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import {
  PanelLeft,
  Plus,
  MessageSquare,
  Settings2,
  PanelRight,
  Paperclip,
  ArrowUp,
  ChevronDown,
  X,
  Trash2,
  Square,
  Play,
  Cpu,
  Check,
  ChevronRight,
  Monitor,
  SlidersHorizontal,
  Activity,
  History,
  FileText,
  ArrowDown,
  LoaderCircle,
  Menu,
} from "lucide-react";
import {
  api,
  defaults,
  type Info,
  type Session,
  type Settings,
  type Skill,
  type Run,
  type Provider,
} from "./api";
import { Inspector, Turn, skills, names } from "./Output";
import { Scene } from "./Scene";
import "@fontsource-variable/inter";
import "./style.css";

const providers = { aicrew: "AICrew", openrouter: "OpenRouter", demo: "Демо" };
function Modal({
  title,
  close,
  children,
}: {
  title: string;
  close: () => void;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const el = ref.current!;
    el.showModal();
    return () => el.close();
  }, []);
  return (
    <dialog
      ref={ref}
      onCancel={close}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
    >
      <div className="dialogBody">
        <header>
          {title}
          <button className="icon push" aria-label="Закрыть" onClick={close}>
            <X />
          </button>
        </header>
        {children}
      </div>
    </dialog>
  );
}
function Configure({
  config,
  info,
  apply,
  close,
  exists,
}: {
  config: Settings;
  info: Info;
  apply: (s: Settings) => void;
  close: () => void;
  exists: boolean;
}) {
  const [next, set] = useState(config);
  const provider = next.provider;
  const demo = provider === "demo";
  function pick(p: Provider) {
    const model = info.models[p as "aicrew" | "openrouter"]?.[0] || "FakeLLM";
    set({
      ...next,
      provider: p,
      model,
      analysis: p === "aicrew" ? "nemo-fast" : model,
      files: false,
      execute_tests: false,
    });
  }
  return (
    <Modal title="Настройки сессии" close={close}>
      <div className="tabs">
        {(Object.keys(providers) as Provider[]).map((p) => (
          <button
            key={p}
            className={p === provider ? "active" : ""}
            onClick={() => pick(p)}
          >
            {providers[p]}
          </button>
        ))}
      </div>
      {demo ? (
        <>
          <p>
            Деморежим использует заранее подготовленные ответы FakeLLM. Скиллы
            выполняются локально. Запросов к API нет.
          </p>
          <label>
            Сценарий
            <select
              value={next.example}
              onChange={(e) =>
                set({ ...next, example: e.target.value as Skill })
              }
            >
              {names.map((n) => (
                <option key={n} value={n}>
                  {skills[n].label}
                </option>
              ))}
            </select>
          </label>
        </>
      ) : (
        <>
          {!info.configured[provider] && (
            <p className="warning">
              Ключ не найден. Добавьте ключ провайдера в .env на сервере.
            </p>
          )}
          <datalist id="models">
            {info.models[provider].map((m) => (
              <option value={m} key={m} />
            ))}
          </datalist>
          {(["model", "analysis"] as const).map((field) => (
            <label key={field}>
              {field === "model" ? "Основная модель" : "Модель скиллов"}
              <input
                list="models"
                value={next[field]}
                onFocus={(e) => e.target.select()}
                onChange={(e) => set({ ...next, [field]: e.target.value })}
              />
            </label>
          ))}
          {info.runtime && (
            <label className="row">
              <input
                type="checkbox"
                checked={next.execute_tests}
                onChange={(e) =>
                  set({
                    ...next,
                    execute_tests: e.target.checked,
                    files: false,
                    skills:
                      e.target.checked && !next.skills.includes("testing")
                        ? [...next.skills, "testing"]
                        : next.skills,
                  })
                }
              />
              Отдельный проект · создание файлов, pytest и исправление кода
            </label>
          )}
          {next.execute_tests ? (
            <p>
              Проект сохраняется на диске после удаления чата. Код выполняется
              без сети в режиме чтения.
            </p>
          ) : info.workspace ? (
            <label className="row">
              <input
                type="checkbox"
                checked={next.files}
                onChange={(e) => set({ ...next, files: e.target.checked })}
              />
              Разрешить чтение файлов из {info.workspace}
            </label>
          ) : (
            <p>
              Доступ к файловой системе выключен. Для чтения укажите папку через{" "}
              <code>--workspace</code> при запуске сервера.
            </p>
          )}
        </>
      )}
      <button
        className="primary"
        disabled={!next.model.trim() || !next.analysis.trim()}
        onClick={() => apply(next)}
      >
        {exists ? "Начать новую сессию" : "Применить"}
        <Check />
      </button>
    </Modal>
  );
}

function App() {
  const [info, setInfo] = useState<Info>();
  const [online, setOnline] = useState(false);
  const [sessions, setSessions] = useState<Session[]>([]);
  const [id, select] = useState<string | null>(null);
  const [config, configure] = useState(defaults);
  const [side, toggleSide] = useState(window.innerWidth > 900);
  const [inspector, inspect] = useState(false);
  const [draft, setDraft] = useState("");
  const [attached, attach] = useState<{ name: string; text: string }>();
  const [dialog, open] = useState<"settings" | "models" | "delete" | null>(
    null,
  );
  const [remove, setRemove] = useState("");
  const [error, warn] = useState("");
  const [pending, lock] = useState(false);
  const [stopping, stop] = useState(false);
  const [away, scrollAway] = useState(false);
  const input = useRef<HTMLTextAreaElement>(null);
  const upload = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  const current = sessions.find((s) => s.id === id);
  useEffect(() => {
    if (id) sessionStorage.setItem("harness-session", id);
  }, [id]);
  const settings = current?.settings ?? config;
  const last = current?.runs.at(-1);
  const running = last?.status === "running";
  const demo = settings.provider === "demo";
  const busy = running || pending;
  const defaultPrompt = demo && info ? info.examples[settings.example] : "";
  const reset = (s: Settings = config) => {
    sessionStorage.removeItem("harness-session");
    select(null);
    configure(s);
    setDraft("");
    attach(undefined);
    open(null);
    inspect(false);
    warn("");
    stop(false);
    scrollAway(false);
    if (window.innerWidth <= 900) toggleSide(false);
    requestAnimationFrame(() => input.current?.focus());
  };
  const setSession = (sid: string) => {
    select(sid);
    setDraft("");
    attach(undefined);
    open(null);
    warn("");
    stop(false);
    scrollAway(false);
    if (window.innerWidth <= 900) toggleSide(false);
  };
  function fail(e: unknown) {
    warn(
      e instanceof Error && !(e instanceof TypeError)
        ? e.message
        : "Нет связи с сервером. Проверьте запуск Harness и повторите запрос.",
    );
  }
  useEffect(() => {
    let loaded = false;
    async function sync() {
      try {
        const i = await api<Info>("info");
        if (!loaded) {
          const history = await api<Session[]>("sessions");
          setSessions(history);
          loaded = true;
          const saved = history.find(
            (s) => s.id === sessionStorage.getItem("harness-session"),
          );
          select(saved?.id ?? null);
          if (saved && window.innerWidth > 1100) inspect(true);
          if (!i.configured.aicrew && i.configured.openrouter)
            configure({
              ...defaults,
              provider: "openrouter",
              model: i.models.openrouter[0],
              analysis: i.models.openrouter[0],
            });
        }
        setInfo(i);
        setOnline(true);
      } catch {
        setOnline(false);
        loaded = false;
      }
    }
    sync();
    const timer = setInterval(sync, 8000);
    return () => clearInterval(timer);
  }, []);
  useEffect(() => {
    const media = window.matchMedia("(max-width: 900px)");
    function resize() {
      toggleSide(!media.matches);
      if (media.matches) inspect(false);
    }
    media.addEventListener("change", resize);
    return () => media.removeEventListener("change", resize);
  }, []);
  const streaming = sessions
    .filter((s) => s.runs.at(-1)?.status === "running")
    .map((s) => s.id)
    .join(",");
  useEffect(() => {
    if (!streaming) return;
    const feeds = streaming.split(",").map((key) => {
      const stream = new EventSource("/api/sessions/" + key + "/stream");
      stream.onmessage = (event) => {
        const { index, run }: { index: number; run: Run } = JSON.parse(
          event.data,
        );
        setSessions((prev) =>
          prev.map((s) =>
            s.id === key
              ? { ...s, runs: s.runs.map((r, i) => (i === index ? run : r)) }
              : s,
          ),
        );
        if (run.status !== "running") stream.close();
      };
      stream.onerror = () => {
        setOnline(false);
        if (stream.readyState === 2)
          api<Session[]>("sessions").then(setSessions).catch(fail);
      };
      return stream;
    });
    return () => feeds.forEach((s) => s.close());
  }, [streaming]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (!dialog && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        reset();
      }
      if (e.key === "Escape" && !document.querySelector("dialog[open]")) {
        open(null);
        inspect(false);
        if (window.innerWidth <= 900) toggleSide(false);
      }
    };
    function outside(e: PointerEvent) {
      if (dialog === "models" && !menu.current?.contains(e.target as Node))
        open(null);
    }
    window.addEventListener("keydown", key);
    window.addEventListener("pointerdown", outside);
    return () => {
      window.removeEventListener("keydown", key);
      window.removeEventListener("pointerdown", outside);
    };
  });
  useEffect(() => {
    const el = input.current;
    if (el) {
      el.style.height = "auto";
      el.style.height = Math.min(el.scrollHeight, 175) + "px";
    }
  }, [draft, id, defaultPrompt]);
  useEffect(() => {
    const el = list.current;
    if (el && !away) el.scrollTop = el.scrollHeight;
  }, [last, id, away, inspector]);
  useEffect(() => {
    if (!running) stop(false);
  }, [running]);
  function changeSkill(n: Skill) {
    if (current) return;
    configure({
      ...config,
      execute_tests: config.execute_tests && n !== "testing",
      skills: config.skills.includes(n)
        ? config.skills.filter((s) => s !== n)
        : [...config.skills, n],
    });
  }
  function sample(n: Skill) {
    if (!info) return;
    configure({
      ...config,
      example: n,
      execute_tests: config.execute_tests && n === "testing",
      skills:
        n === "clarification"
          ? [n]
          : config.skills.includes("clarification")
            ? ["clarification", n]
            : [n],
    });
    setDraft(
      n === "clarification" && !demo
        ? "Реализуй поиск по записям. Сначала уточни у меня требования к данным и критерию поиска."
        : config.execute_tests && n === "testing"
          ? "Создай Python-модуль с функциями сложения, деления и вычисления факториала. Сохрани модуль и тесты pytest, запусти их и исправь найденные ошибки реализации."
          : info.examples[n],
    );
    input.current?.focus();
  }
  async function send(text: string) {
    if (!text.trim() || busy) return;
    const message = attached
      ? text +
        "\n\nФайл " +
        attached.name +
        "\n\n```\n" +
        attached.text +
        "\n```"
      : text;
    if (message.length > 50000) {
      warn("Сократите запрос вместе с файлом до 50 000 символов.");
      return;
    }
    lock(true);
    warn("");
    open(null);
    try {
      const session = current || (await api<Session>("sessions", config));
      if (!current) {
        select(session.id);
        setSessions((prev) => [session, ...prev]);
      }
      const result = await api<Session>("sessions/" + session.id + "/send", {
        text: message,
      });
      setSessions((prev) => [
        result,
        ...prev.filter((s) => s.id !== result.id),
      ]);
      select(result.id);
      setDraft("");
      attach(undefined);
      scrollAway(false);
      if (!current && window.innerWidth > 1100) inspect(true);
      requestAnimationFrame(() => input.current?.focus());
    } catch (e) {
      fail(e);
    } finally {
      lock(false);
    }
  }
  async function cancel() {
    stop(true);
    try {
      await api("sessions/" + id + "/stop", {});
    } catch (e) {
      stop(false);
      fail(e);
    }
  }
  async function destroy() {
    try {
      await api("sessions/" + remove, undefined, "DELETE");
      setSessions((prev) => prev.filter((s) => s.id !== remove));
      if (id === remove) reset();
    } catch (e) {
      fail(e);
    } finally {
      open(null);
    }
  }
  async function file(file?: File) {
    if (!file) return;
    if (/^\.env(?:\.|$)/i.test(file.name)) {
      warn("Файлы .env нельзя прикреплять к запросу.");
      return;
    }
    try {
      if (file.size > 48000)
        throw new Error("Выберите текстовый файл до 48 КБ.");
      const text = new TextDecoder("utf-8", { fatal: true }).decode(
        await file.arrayBuffer(),
      );
      if (text.includes("\0") || !text.trim()) throw new Error();
      attach({ name: file.name, text });
      warn("");
    } catch {
      warn("Нужен непустой текстовый файл в UTF-8 до 48 КБ.");
    }
  }
  const prompt = demo && !current ? defaultPrompt : draft;
  const demoDone = demo && last?.status === "done";
  const composer = (
    <div className="composeWrap" ref={menu}>
      {!online && (
        <div className="notice error">Подключение к локальному серверу…</div>
      )}
      {error && (
        <div className="notice error" role="alert">
          {error}
          <button className="icon push" onClick={() => warn("")}>
            <X />
          </button>
        </div>
      )}
      {demo && (
        <div className="demoBar">
          <Play />
          Демо · фиксированный сценарий
          <button onClick={() => open("settings")}>Сменить режим</button>
        </div>
      )}
      {demoDone ? (
        <button className="new again" onClick={() => reset()}>
          Новая сессия <Plus />
        </button>
      ) : (
        <div className="composer">
          {attached && (
            <div className="attachment">
              <FileText />
              {attached.name}
              <button
                onClick={() => attach(undefined)}
                aria-label="Убрать файл"
              >
                <X />
              </button>
            </div>
          )}
          <textarea
            ref={input}
            value={prompt}
            aria-label="Задача"
            readOnly={pending || (demo && !current)}
            rows={1}
            placeholder={
              current
                ? last?.status === "waiting"
                  ? "Или ответьте одним сообщением…"
                  : "Продолжите диалог…"
                : "Опишите задачу или вставьте код…"
            }
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (
                e.key === "Enter" &&
                !e.shiftKey &&
                !e.nativeEvent.isComposing
              ) {
                e.preventDefault();
                send(prompt);
              }
            }}
          />
          <div className="row tools">
            {!demo && (
              <>
                <input
                  hidden
                  type="file"
                  ref={upload}
                  onChange={(e) => {
                    file(e.target.files?.[0]);
                    e.target.value = "";
                  }}
                />
                <button
                  className="icon"
                  title="Прикрепить текстовый файл"
                  aria-label="Прикрепить текстовый файл"
                  onClick={() => upload.current?.click()}
                >
                  <Paperclip />
                </button>
                <span className="divider" />
              </>
            )}
            <button
              className="model"
              title="Модель и настройки"
              onClick={() =>
                open(
                  dialog === "models"
                    ? null
                    : current || demo
                      ? "settings"
                      : "models",
                )
              }
            >
              <Cpu />
              {demo ? "FakeLLM" : settings.model}
              <ChevronDown />
            </button>
            <span className="push keyhint">
              {!busy && (
                <>
                  Enter <span>↵</span>
                </>
              )}
            </span>
            <button
              className="send"
              disabled={
                pending ||
                stopping ||
                (!busy && (!prompt.trim() || !online || !info))
              }
              aria-label={running ? "Остановить" : "Отправить"}
              onClick={() => (running ? cancel() : send(prompt))}
            >
              {pending || stopping ? (
                <LoaderCircle className="spin" />
              ) : running ? (
                <Square fill="currentColor" />
              ) : (
                <ArrowUp />
              )}
            </button>
          </div>
          {dialog === "models" && info && settings.provider !== "demo" && (
            <div className="popup">
              <h3>{providers[settings.provider]}</h3>
              {info.models[settings.provider].map((m) => (
                <button
                  key={m}
                  onClick={() => {
                    configure({ ...config, model: m });
                    open(null);
                  }}
                >
                  {m}
                  {m === config.model && <Check className="push" />}
                </button>
              ))}
              <hr />
              <button onClick={() => open("settings")}>
                <SlidersHorizontal />
                Все настройки
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
  return (
    <div
      className={
        "shell" + (side ? " expanded" : "") + (inspector ? " inspecting" : "")
      }
    >
      {side && (
        <>
          <div className="veil left" onClick={() => toggleSide(false)} />
          <aside className="sidebar">
            <header>
              <img src="/mark.svg" />
              Harness
              <button
                className="icon push"
                aria-label="Свернуть меню"
                onClick={() => toggleSide(false)}
              >
                <PanelLeft />
              </button>
            </header>
            <button className="new" onClick={() => reset()}>
              <Plus />
              Новая сессия<kbd>Ctrl K</kbd>
            </button>
            <section className="skillList">
              <h3>Скиллы</h3>
              {names.map((n) => {
                const s = skills[n],
                  on = demo
                    ? n === settings.example
                    : settings.skills.includes(n);
                return (
                  <button
                    key={n}
                    className={"skill " + n}
                    title={
                      current
                        ? "Состав скиллов фиксируется при запуске сессии"
                        : s.hint
                    }
                    role="switch"
                    aria-checked={on}
                    disabled={!!current}
                    onClick={() => (demo ? sample(n) : changeSkill(n))}
                  >
                    <i>
                      <s.icon />
                    </i>
                    {s.label}
                    <span className={"toggle push" + (on ? " on" : "")} />
                  </button>
                );
              })}
            </section>
            <section className="history">
              <h3>История сессий</h3>
              {!sessions.length && (
                <div className="empty">
                  <History />
                  Пока нет сессий
                </div>
              )}
              {sessions.map((s) => (
                <div
                  key={s.id}
                  className={"session " + (s.id === id ? "chosen" : "")}
                >
                  <button onClick={() => setSession(s.id)}>
                    {s.settings.provider === "demo" ? (
                      <Play />
                    ) : s.runs.at(-1)?.status === "running" ? (
                      <LoaderCircle className="spin" />
                    ) : (
                      <MessageSquare />
                    )}
                    <span>{s.runs[0]?.text || "Новая сессия"}</span>
                  </button>
                  <button
                    className="icon del"
                    aria-label="Удалить сессию"
                    disabled={s.runs.at(-1)?.status === "running"}
                    onClick={() => {
                      setRemove(s.id);
                      open("delete");
                    }}
                  >
                    <Trash2 />
                  </button>
                </div>
              ))}
            </section>
            <footer>
              <button onClick={() => open("settings")}>
                <Settings2 />
                Настройки
              </button>
              <div className="connection">
                <span className={online ? "connected" : ""} />
                {online ? "Сервер подключён" : "Нет связи с сервером"}
                <Monitor className="push" />
              </div>
            </footer>
          </aside>
        </>
      )}
      <main>
        <header className="bar">
          {!side && (
            <button
              className="icon"
              aria-label="Открыть меню"
              onClick={() => toggleSide(true)}
            >
              <Menu />
            </button>
          )}
          <span className="crumb">Рабочая область</span>
          <ChevronRight className="crumb" />
          <b>{current?.runs[0]?.text.split("\n")[0] || "Новая сессия"}</b>
          {demo && <em>Демо</em>}
          <button
            className={"inspectorBtn push" + (inspector ? " selected" : "")}
            onClick={() => inspect(!inspector)}
            aria-label="Инспектор"
          >
            {inspector ? (
              <PanelRight />
            ) : (
              <>
                <Activity />
                <span>Инспектор</span>
              </>
            )}
          </button>
        </header>
        {!current ? (
          <div className="home">
            <div className="intro">
              <Scene />
              <h1>Над чем поработаем?</h1>
              <p>Опишите задачу, а агент поможет с кодом, ревью и тестами.</p>
              {composer}
              <div className="samples">
                {names.map((n) => {
                  const s = skills[n];
                  return (
                    <button key={n} className={n} onClick={() => sample(n)}>
                      <s.icon />
                      {s.example}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        ) : (
          <>
            <div
              className="feed"
              ref={list}
              onScroll={(e) => {
                const el = e.currentTarget;
                scrollAway(
                  el.scrollHeight - el.scrollTop - el.clientHeight > 110,
                );
              }}
            >
              <div className="turns">
                {current.runs.map((r, i) => (
                  <Turn
                    key={current.id + i}
                    run={r}
                    latest={i === current.runs.length - 1}
                    locked={busy}
                    send={send}
                  />
                ))}
              </div>
            </div>
            <div className="bottom">
              {away && (
                <button
                  className="jump"
                  onClick={() => scrollAway(false)}
                  aria-label="К последнему ответу"
                >
                  <ArrowDown />
                </button>
              )}
              {composer}
            </div>
          </>
        )}
      </main>
      {inspector && (
        <>
          <div className="veil right" onClick={() => inspect(false)} />
          <Inspector key={id} session={current} close={() => inspect(false)} />
        </>
      )}
      {dialog === "settings" && info && (
        <Configure
          config={settings}
          info={info}
          close={() => open(null)}
          exists={!!current}
          apply={(next) => {
            if (current) reset(next);
            else {
              configure(next);
              open(null);
              if (next.provider === "demo") {
                setDraft("");
                attach(undefined);
              }
            }
            if (window.innerWidth <= 900) toggleSide(false);
          }}
        />
      )}
      {dialog === "delete" && (
        <Modal title="Удалить сессию?" close={() => open(null)}>
          <p>Переписка и история выполнения будут удалены из памяти сервера.</p>
          <div className="row spread">
            <button onClick={() => open(null)}>Отмена</button>
            <button className="primary" onClick={destroy}>
              Удалить
            </button>
          </div>
        </Modal>
      )}
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
