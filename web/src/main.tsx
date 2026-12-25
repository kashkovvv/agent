import { ModelPicker } from "./ModelPicker";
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
const starters = {
  plan: "Через неделю я защищаю проект. У меня есть час в день. Составь план на 7 дней с конкретным результатом на каждый день. Оставь время на репетицию и подготовку к вопросам.",
  clarification:
    "Хочу сделать бота для записи клиентов. Сначала уточни, как должна работать запись. Задай до трёх вопросов, дождись моих ответов и составь краткое ТЗ.",
  review: `Проведи ревью функции mean. Для пустого списка она должна вернуть 0, для остальных — среднее арифметическое. Покажи, на каком входе возникает ошибка, объясни причину и предложи минимальную правку. В проекте ничего не меняй.

    def mean(values):
        return sum(values) / len(values)`,
  testing: `Напиши тесты на pytest для функции clamp из модуля limits. Проверь пять случаев для диапазона от 0 до 10 — ниже границы, на каждой границе, внутри и выше. Покажи код тестов и команду запуска. Файлы не создавай, тесты не запускай.

    def clamp(x, low, high):
        return min(max(x, low), high)`,
  execute: `Создай limits.py с функцией ниже и test_limits.py с тестами на pytest. Проверь значения −1, 0, 5, 10 и 11 для диапазона от 0 до 10. Запусти pytest и сообщи, сколько тестов прошло. При ошибке покажи причину.

    def clamp(x, low, high):
        return min(max(x, low), high)`,
};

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
  onModels,
}: {
  config: Settings;
  info: Info;
  apply: (s: Settings) => void;
  close: () => void;
  exists: boolean;
  onModels: (provider: keyof Info["models"], models: string[]) => void;
}) {
  const [next, set] = useState(config);
  const [shared, setShared] = useState(
    config.files || config.write_files || config.execute_tests,
  );

  const [notice, setNotice] = useState("");
  const provider = next.provider;
  const demo = provider === "demo";
  function pick(p: Provider) {
    setShared(false);
    setNotice("");
    const model = info.models[p as "aicrew" | "openrouter"]?.[0] || "FakeLLM";
    set({
      ...next,
      provider: p,
      model,
      analysis: p === "aicrew" ? "nemo-fast" : model,
      mode:
        p === "demo" || !info.runtime
          ? "none"
          : next.provider === "demo"
            ? defaults.mode
            : next.mode,
      project: "",
      create: true,
      files: false,
      write_files: false,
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
          <button
            className="subtle"
            disabled={notice === "Загрузка…"}
            onClick={async () => {
              setNotice("Загрузка…");
              try {
                const models = await api<string[]>("models/" + provider, {});
                onModels(provider, models);
                setNotice("Моделей у провайдера · " + models.length);
              } catch {
                setNotice(
                  "Каталог недоступен. Используется сохранённый список.",
                );
              }
            }}
          >
            Обновить модели
          </button>
          {notice && <small role="status">{notice}</small>}
          {(["model", "analysis"] as const).map((field) => (
            <ModelPicker
              key={provider + field}
              label={field === "model" ? "Основная модель" : "Модель навыков"}
              value={next[field]}
              models={info.models[provider]}
              select={(v) => set({ ...next, [field]: v })}
            />
          ))}
          {info.runtime && (
            <>
              <label>
                Доступ к проекту
                <select
                  value={shared ? "shared" : next.mode}
                  onChange={(e) => {
                    const shared = e.target.value === "shared";
                    setShared(shared);
                    set({
                      ...next,
                      project: "",
                      create: true,
                      ask: true,
                      write_files: false,
                      execute_tests: false,
                      mode: shared
                        ? "none"
                        : (e.target.value as Settings["mode"]),
                      files: false,
                    });
                  }}
                >
                  {info.workspace && (
                    <option value="shared">Общая папка workspace</option>
                  )}
                  <option value="none">Без доступа</option>
                  <option value="read">Чтение</option>
                  <option value="write">Чтение и создание файлов</option>
                  <option value="execute">Файлы и выполнение без сети</option>
                </select>
              </label>
              {next.mode !== "none" && (
                <>
                  <div className="tabs">
                    <button
                      className={next.create ? "active" : ""}
                      onClick={() =>
                        set({ ...next, create: true, project: "" })
                      }
                    >
                      Новая папка
                    </button>
                    <button
                      className={!next.create ? "active" : ""}
                      onClick={() => set({ ...next, create: false })}
                    >
                      Открыть проект
                    </button>
                  </div>
                  <label>
                    Папка в {info.root}
                    <input
                      value={next.project}
                      placeholder={
                        next.create ? "Автоматическое имя" : "Имя папки"
                      }
                      onChange={(e) =>
                        set({ ...next, project: e.target.value })
                      }
                    />
                  </label>
                  {next.mode !== "read" && (
                    <label className="row">
                      <input
                        type="checkbox"
                        checked={next.ask}
                        onChange={(e) =>
                          set({ ...next, ask: e.target.checked })
                        }
                      />
                      Подтверждать каждую запись и запуск
                    </label>
                  )}
                  <p>
                    Файлы сохраняются после удаления чата. Содержимое проекта
                    может передаваться модели.
                  </p>
                </>
              )}
            </>
          )}
          {info.workspace && (shared || !info.runtime) && (
            <>
              <strong>Рабочая папка</strong>
              <p style={{ overflowWrap: "anywhere" }}>{info.workspace}</p>
              <label className="row">
                <input
                  type="checkbox"
                  checked={next.files}
                  disabled={!info.workspace && !next.execute_tests}
                  onChange={(e) => set({ ...next, files: e.target.checked })}
                />
                Читать файлы и список каталогов
              </label>
              <label className="row">
                <input
                  type="checkbox"
                  checked={next.write_files}
                  disabled={
                    (!info.workspace && !next.execute_tests) ||
                    (next.skills.includes("review") &&
                      !next.skills.includes("testing"))
                  }
                  onChange={(e) =>
                    set({ ...next, write_files: e.target.checked })
                  }
                />
                Создавать и изменять файлы
              </label>
              <label className="row">
                <input
                  type="checkbox"
                  checked={next.execute_tests}
                  onChange={(e) =>
                    set({
                      ...next,
                      execute_tests: e.target.checked,
                      ...(!info.workspace && !e.target.checked
                        ? { files: false, write_files: false }
                        : {}),
                      skills:
                        e.target.checked && !next.skills.includes("testing")
                          ? [...next.skills, "testing"]
                          : next.skills,
                    })
                  }
                />
                Запускать pytest · включает скилл тестирования
              </label>
              {next.skills.includes("review") &&
                !next.skills.includes("testing") && (
                  <p>Самостоятельное ревью допускает только чтение.</p>
                )}
              {(next.write_files || next.execute_tests) && (
                <label className="row">
                  <input
                    type="checkbox"
                    checked={next.ask}
                    onChange={(e) => set({ ...next, ask: e.target.checked })}
                  />
                  Подтверждать каждую запись и запуск
                </label>
              )}
              {next.execute_tests && (
                <p>
                  Тесты читают проект и могут передать вывод модели. Для запуска
                  используется .venv в папке проекта и Linux с bwrap.
                </p>
              )}
              {(next.files || next.write_files) && (
                <p>
                  Выберите проект без секретов. Изменения сохраняются после
                  удаления чата.
                </p>
              )}
            </>
          )}
        </>
      )}
      <button
        className="primary"
        disabled={
          !next.model.trim() ||
          !next.analysis.trim() ||
          (next.mode !== "none" && !next.create && !next.project.trim())
        }
        onClick={() => apply(next)}
      >
        {exists ? "Начать новую сессию" : "Применить"}
        <Check />
      </button>
    </Modal>
  );
}

function App() {
  const [connection, setInfo] = useState<Info>();
  const [remote, setRemote] = useState<Partial<Info["models"]>>({});
  const info = connection && {
    ...connection,
    models: { ...connection.models, ...remote },
  };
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
          const cached = sessionStorage.getItem("harness-config");
          const initial = {
            ...defaults,
            skills: Object.keys(i.catalog) as Skill[],
          };
          if (!i.runtime) initial.mode = "none";
          if (cached) {
            const previous: Settings = JSON.parse(cached);
            configure({
              ...initial,
              ...previous,
              skills: previous.skills.filter((name) => name in i.catalog),
              mode:
                i.runtime && previous.provider !== "demo"
                  ? previous.mode
                  : "none",
              project: "",
              create: true,
              files: false,
              write_files: false,
              execute_tests: false,
              ask: true,
            });
          } else if (!i.configured.aicrew && i.configured.openrouter)
            configure({
              ...initial,
              provider: "openrouter",
              model: i.models.openrouter[0],
              analysis: i.models.openrouter[0],
            });
          else configure(initial);
        }
        if (!loaded) return;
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
        const {
          index,
          run,
        }: { index: number; run: Run & Pick<Session, "grants" | "blocked"> } =
          JSON.parse(event.data);
        setSessions((prev) =>
          prev.map((s) =>
            s.id === key
              ? {
                  ...s,
                  grants: run.grants,
                  blocked: run.blocked,
                  runs: s.runs.map((r, i) => (i === index ? run : r)),
                }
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
      el.style.height =
        Math.min(
          el.scrollHeight,
          current ? 175 : Math.min(290, window.innerHeight * 0.4),
        ) + "px";
    }
  }, [draft, id, defaultPrompt]);
  useEffect(() => {
    const el = list.current;
    if (el && !away) el.scrollTop = el.scrollHeight;
  }, [last, id, away, inspector]);
  useEffect(() => {
    if (!running) stop(false);
  }, [running]);
  useEffect(() => {
    if (info) sessionStorage.setItem("harness-config", JSON.stringify(config));
  }, [config, info]);
  function changeSkill(n: Skill) {
    if (current) return;
    const skills = config.skills.includes(n)
      ? config.skills.filter((s) => s !== n)
      : [...config.skills, n];
    const execute_tests = config.execute_tests && skills.includes("testing");
    const available = !!info?.workspace || execute_tests;
    configure({
      ...config,
      skills,
      execute_tests,
      files: available && config.files,
      write_files:
        available &&
        config.write_files &&
        (!skills.includes("review") || skills.includes("testing")),
    });
  }
  function sample(n: Skill) {
    if (!info) return;
    if (demo) configure({ ...config, example: n });
    else
      setDraft(
        n === "testing" && config.mode === "execute"
          ? starters.execute
          : starters[n],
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
      if (
        !current &&
        window.innerWidth > 1100 &&
        (config.mode !== "none" || demo)
      )
        inspect(true);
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
      {settings.files && (
        <div className="location">{info?.workspace} · чтение</div>
      )}
      {settings.mode !== "none" && !demo && (
        <button className="location" onClick={() => open("settings")}>
          <FileText />
          {settings.project || "Новый проект"} ·{" "}
          {
            {
              read: "чтение",
              write: "создание файлов",
              execute: "файлы и запуск",
            }[settings.mode]
          }
          {settings.ask && settings.mode !== "read"
            ? " · с подтверждением"
            : ""}
        </button>
      )}
      {current && settings.automatic && settings.project && !demo && !busy && (
        <details className="accessPanel">
          <summary>
            Права сессии · {current.grants?.length || 0} разрешений ·{" "}
            {current.blocked || 0} отказов
          </summary>
          <div>
            {info?.root}/{settings.project}
          </div>
          {current.grants?.length ? (
            <div>Разрешено · {current.grants.join(", ")}</div>
          ) : null}
          <small>
            Выбор сбрасывает решения для этой папки и сохраняет диалог.
          </small>
          <div className="row">
            {(["read", "ask", "workspace"] as const).map((mode) => (
              <button
                key={mode}
                className="subtle"
                onClick={async () => {
                  try {
                    const updated = await api<Session>(
                      "sessions/" + current.id + "/permissions",
                      {
                        mode: mode === "read" ? "read" : "execute",
                        ask: mode !== "workspace",
                      },
                    );
                    setSessions((prev) =>
                      prev.map((s) => (s.id === updated.id ? updated : s)),
                    );
                  } catch (e) {
                    fail(e);
                  }
                }}
              >
                {
                  {
                    read: "Только чтение",
                    ask: "Запрашивать",
                    workspace: "Запись и запуск без вопросов",
                  }[mode]
                }
              </button>
            ))}
          </div>
        </details>
      )}
      {last?.approval && (
        <div className="approval" role="alert">
          <b>Подтверждение действия</b>
          <p>
            {last.approval.action} · {last.approval.target}
          </p>
          <p>
            {last.approval.action === "fix_source"
              ? last.approval.target.toLowerCase().includes("test")
                ? "Добавит строку начальных данных в новый упавший тест. Проверки сохранятся."
                : "Заменит реализацию после падения проверки"
              : last.approval.action === "write_file"
                ? "Сохранит файл в проекте"
                : "Запустит код проекта без сети. Может создать окружение с разрешёнными зависимостями."}
          </p>
          <div className="row">
            {last.approval.action !== "fix_source" && (
              <button
                className="subtle"
                onClick={() =>
                  api("sessions/" + id + "/approve", {
                    id: last.approval?.id,
                    allow: true,
                    session: true,
                  }).catch(fail)
                }
              >
                Разрешить {last.approval.action} до конца сессии
              </button>
            )}
            {[false, true].map((allow) => (
              <button
                key={String(allow)}
                className={allow ? "primary" : "subtle"}
                onClick={() =>
                  api("sessions/" + id + "/approve", {
                    id: last.approval?.id,
                    allow,
                  }).catch(fail)
                }
              >
                {allow ? "Разрешить" : "Отклонить"}
              </button>
            ))}
          </div>
        </div>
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
            <div
              className="popup"
              onKeyDown={(e) => {
                if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                  e.preventDefault();
                  const items = Array.from(
                    e.currentTarget.querySelectorAll("button"),
                  );
                  items[
                    (items.indexOf(e.target as HTMLButtonElement) +
                      (e.key === "ArrowDown" ? 1 : -1) +
                      items.length) %
                      items.length
                  ].focus();
                }
              }}
            >
              <h3>{providers[settings.provider]}</h3>
              {info.models[settings.provider].map((m) => (
                <button
                  key={m}
                  autoFocus={m === config.model}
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
              <h3>Доступные навыки</h3>
              {(demo
                ? names
                : (Object.keys(info?.catalog || skills) as Skill[])
              ).map((n) => {
                const s = skills[n] || {
                    icon: Activity,
                    label: info?.catalog[n]?.label,
                    hint: info?.catalog[n]?.description,
                  },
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
              <p>Задайте вопрос, разберите идею или поработайте с проектом.</p>
              {composer}
              <div className="samples">
                {!demo && (
                  <button
                    onClick={() => {
                      setDraft(starters.plan);
                      input.current?.focus();
                    }}
                  >
                    <History />
                    Составить план
                  </button>
                )}
                {names.map((n) => {
                  const s = skills[n];
                  return (
                    <button key={n} className={n} onClick={() => sample(n)}>
                      <s.icon />
                      {n === "testing" && settings.mode === "execute"
                        ? "Создать и проверить"
                        : s.example}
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
          onModels={(provider, models) =>
            setRemote((prev) => ({ ...prev, [provider]: models }))
          }
          apply={(next) => {
            if (current)
              reset({
                ...next,
                create:
                  next.project === current.settings.project &&
                  next.project !== ""
                    ? false
                    : next.create,
              });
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
