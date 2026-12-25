import { Scene } from "./Scene";
import { useState } from "react";
import { lazy, Suspense } from "react";
const Prose = lazy(() => import("./Prose"));
import {
  Check,
  Copy,
  MessageCircleQuestion,
  ScanLine,
  FlaskConical,
  ChevronsRight,
  ArrowUp,
  LoaderCircle,
  AlertCircle,
  RotateCcw,
  Cpu,
  X,
  Activity,
  ChevronRight,
  Wrench,
  Square,
  CircleHelp,
} from "lucide-react";
import type { Run, Skill, Trace, Session } from "./api";

export const skills = {
  clarification: {
    label: "Уточнения",
    icon: MessageCircleQuestion,
    example: "Уточнить задачу",
    hint: "Задаёт вопросы по недостающим требованиям",
  },
  review: {
    label: "Ревью кода",
    icon: ScanLine,
    example: "Проверить код",
    hint: "Проверяет код и предлагает исправления",
  },
  testing: {
    label: "Тестирование",
    icon: FlaskConical,
    example: "Написать тесты",
    hint: "Готовит тесты по контракту",
  },
};
export const names = Object.keys(skills) as Skill[];
export const states = {
  partial: "Выполнено частично",
  running: "В работе",
  waiting: "Ждёт ответа",
  done: "Ход завершён",
  error: "Ошибка",
  cancelled: "Остановлено",
};
export const ms = (time: number) =>
  time < 1000 ? time + " мс" : (time / 1000).toFixed(1) + " с";

export function Copier({ read, label }: { read: () => string; label: string }) {
  const [state, set] = useState("");
  return (
    <button
      className="subtle copy"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(read());
          set("Скопировано");
        } catch {
          set("Нет доступа к буферу");
        }
        setTimeout(() => set(""), 1800);
      }}
    >
      {state === "Скопировано" ? <Check /> : <Copy />}
      {state || label}
    </button>
  );
}
function Questions({
  run,
  send,
  locked,
}: {
  run: Run;
  send: (text: string) => void;
  locked: boolean;
}) {
  const [answers, set] = useState<string[]>(run.questions.map(() => ""));
  const [saved, save] = useState<Record<number, string>>({});
  const delegate = "На выбор агента";
  const filled = answers.flatMap((v, i) =>
    v.trim() ? [run.questions[i] + " — " + v.trim()] : [],
  );
  return (
    <div className="questions">
      <div className="row">
        <MessageCircleQuestion />
        Уточнение требований
        <span className="push">
          {answers.filter((v) => v.trim()).length} из {answers.length}
        </span>
      </div>
      {run.questions.map((q, i) => (
        <div key={i} className="question">
          <label htmlFor={"answer" + i}>
            {i + 1}. {q}
          </label>
          <div className="row">
            <textarea
              id={"answer" + i}
              rows={1}
              placeholder="Ваш ответ"
              disabled={answers[i] === delegate}
              value={answers[i]}
              onChange={(e) =>
                set(answers.map((v, j) => (j === i ? e.target.value : v)))
              }
            />
            <button
              className="subtle"
              onClick={() => {
                const reset = answers[i] === delegate;
                if (!reset) save({ ...saved, [i]: answers[i] });
                set(
                  answers.map((v, j) =>
                    j !== i ? v : reset ? saved[i] || "" : delegate,
                  ),
                );
              }}
            >
              {answers[i] === delegate ? "Ответить самому" : "Реши сам"}
            </button>
          </div>
        </div>
      ))}
      <div className="row spread">
        <button
          className="subtle"
          disabled={locked}
          onClick={() =>
            send(
              [
                ...filled,
                "Реши все оставшиеся вопросы сам, без дальнейших уточнений.",
              ].join("\n"),
            )
          }
        >
          <ChevronsRight />
          {filled.length ? "Доверить остальное" : "Доверить всё агенту"}
        </button>
        <button
          className="primary"
          disabled={locked || !answers.some((v) => v.trim())}
          onClick={() => send(filled.join("\n"))}
        >
          Продолжить <ArrowUp />
        </button>
      </div>
    </div>
  );
}
function phase(run: Run) {
  const a = run.active;
  if (run.approval) return "Ждёт подтверждения";
  if (!a) return "Обработка запроса";
  if (a.phase === "capacity") return "Ожидает свободного места у модели";
  if (a.name === "notes_main") return "Чтение основного источника";
  if (a.name === "notes_reference") return "Чтение опорного материала";
  if (a.name === "save_notes") return "Сборка TeX и PDF";
  if (a.name === "run_tests")
    return a.phase === "install"
      ? "Установка зависимостей"
      : a.phase === "execute"
        ? "Запуск pytest"
        : "Подготовка окружения";
  if (a.kind === "tool") return a.name;
  if (a.skill) return skills[a.skill as Skill]?.label || a.skill;
  return a.phase === "analysis" ? "Анализ требований" : "Подготовка ответа";
}
export function Turn({
  sessionId,
  run,
  latest,
  send,
  locked,
}: {
  sessionId: string;
  run: Run;
  latest: boolean;
  send: (text: string) => void;
  locked: boolean;
}) {
  return (
    <article>
      <div className="user">
        {run.text.length > 750 ? (
          <details>
            <summary>{run.text.slice(0, 125)}… ↓</summary>
            {run.text}
          </details>
        ) : (
          run.text
        )}
      </div>
      <div className="by">
        <Scene
          state={
            run.approval
              ? "permission"
              : run.status === "running" && run.active?.kind === "tool"
                ? "tool"
                : run.status
          }
        />
        Harness
        {run.status === "running" && (
          <span className="row pending" role="status">
            <LoaderCircle />
            {phase(run)}
          </span>
        )}
        {run.status === "partial" && <small>Выполнено частично</small>}
        {run.status === "done" && <small>{ms(run.ms)}</small>}
      </div>
      {run.status === "running" && !run.reply && (
        <div className="progressLine" aria-hidden />
      )}
      {run.status === "waiting" && !latest ? (
        <details className="previous">
          <summary className="row">
            <MessageCircleQuestion />
            Задано вопросов · {run.questions.length}
            <ChevronRight />
          </summary>
          {run.questions.map((q, i) => (
            <p key={i}>{q}</p>
          ))}
        </details>
      ) : run.status === "waiting" && latest ? (
        <Questions run={run} send={send} locked={locked} />
      ) : (
        run.reply && (
          <>
            <div className="prose">
              <Suspense
                fallback={<div className="pending">Оформление ответа…</div>}
              >
                <Prose text={run.reply} />
              </Suspense>
            </div>
            {run.status !== "running" && (
              <Copier label="Копировать ответ" read={() => run.reply} />
            )}
          </>
        )
      )}
      {!!run.artifacts?.length && (
        <div className="noteDownloads">
          {run.artifacts.map((kind) => (
            <a
              key={kind}
              download
              href={`/api/sessions/${sessionId}/notes/${run.id}/${kind}`}
            >
              Скачать{" "}
              {kind === "tex" ? "TeX" : kind === "pdf" ? "PDF" : "Markdown"}
            </a>
          ))}
        </div>
      )}
      {(run.status === "error" || run.status === "cancelled") && (
        <div className={"notice " + run.status}>
          {run.error ? <AlertCircle /> : <Square />}
          <span>
            {run.error || "Ход остановлен. Сообщение не добавлено в контекст."}
          </span>
          {latest && (
            <button
              className="subtle"
              disabled={locked}
              onClick={() => send(run.text)}
            >
              <RotateCcw />
              Повторить
            </button>
          )}
        </div>
      )}
    </article>
  );
}

function TestReport({ data }: { data: Trace["data"] }) {
  const tests = data.tests;
  return (
    <div className="data">
      {data.environment && (
        <div>
          Окружение ·{" "}
          {(
            {
              created: "создано",
              reused: "использовано повторно",
              unavailable: "недоступно",
              install_failed: "ошибка установки",
            } as Record<string, string>
          )[data.environment] || data.environment}
        </div>
      )}
      {!!data.dependencies?.length && (
        <div>Зависимости · {data.dependencies.join(", ")}</div>
      )}
      {data.command && <code>{data.command}</code>}
      {data.exit_code !== undefined && <div>Код выхода · {data.exit_code}</div>}
      {tests && (
        <div>
          Пройдено {tests.passed} из {tests.total} · падений {tests.failed} ·
          ошибок {tests.errors} · пропусков {tests.skipped}
        </div>
      )}
      {data.cases?.map((name, i) => (
        <div key={i}>{name}</div>
      ))}
      {data.diagnosis && <div>{data.diagnosis}</div>}
    </div>
  );
}
function TraceRow({ event: e }: { event: Trace }) {
  const skill = e.kind === "skill" ? skills[e.name as Skill] : undefined;
  const Icon =
    e.kind === "llm_client"
      ? Cpu
      : e.kind === "tool"
        ? Wrench
        : skill?.icon || CircleHelp;
  const data = e.data;
  const detail =
    e.kind === "skill"
      ? data.decision === "reply"
        ? "Ответ скилла"
        : data.decision === "fallback"
          ? "Резервная модель"
          : data.hook === "before"
            ? e.name === "clarification"
              ? "Переход к генерации"
              : "До генерации"
            : "После генерации"
      : e.kind === "tool"
        ? data.path || data.diagnosis || "Инструмент"
        : data.role === "skill"
          ? "Модель скиллов"
          : "Основная модель";
  return (
    <details className={"event " + e.status + " " + (skill ? e.name : "")}>
      <summary>
        <i>
          <Icon />
        </i>
        <div>
          <b>{skill?.label || e.name}</b>
          <small>
            {e.status === "error" ? "Ошибка · " : ""}
            {detail}
          </small>
        </div>
        <small className="push">{ms(e.ms)}</small>
        <ChevronRight />
      </summary>
      {e.name === "run_tests" && data.environment ? (
        <TestReport data={data} />
      ) : (
        <div className="data">
          <div>
            {e.kind} / {e.status}
          </div>
          {Object.entries(data).map(([k, v]) => (
            <div key={k}>
              {k} = {typeof v === "object" ? JSON.stringify(v) : String(v)}
            </div>
          ))}
          {e.usage && (
            <div>
              Токены {e.usage.input_tokens} / {e.usage.output_tokens}
            </div>
          )}
        </div>
      )}
    </details>
  );
}
export function Inspector({
  session,
  close,
}: {
  session?: Session;
  close: () => void;
}) {
  const runs = session?.runs || [];
  const [selected, set] = useState<number>();
  const index = selected ?? runs.length - 1;
  const run = runs[index];
  const models = run?.events.filter((e) => e.kind === "llm_client") || [];
  const usage = models.length > 0 && models.every((e) => e.usage);
  const sum = (field: "input_tokens" | "output_tokens") =>
    models.reduce((n, e) => n + (e.usage?.[field] || 0), 0);
  return (
    <aside className="inspector">
      <header>
        <Activity />
        Инспектор
        <button
          className="icon push"
          aria-label="Закрыть инспектор"
          onClick={close}
        >
          <X />
        </button>
      </header>
      {!run ? (
        <div className="empty">
          <Activity />
          После отправки задачи здесь появятся события агента.
        </div>
      ) : (
        <div className="inspectBody">
          <div className="row spread">
            <select
              aria-label="Номер хода"
              value={index}
              onChange={(e) =>
                set(
                  +e.target.value === runs.length - 1
                    ? undefined
                    : +e.target.value,
                )
              }
            >
              {runs.map((_, i) => (
                <option value={i} key={i}>
                  Ход {i + 1}
                </option>
              ))}
            </select>
            <span className={"status " + run.status}>{states[run.status]}</span>
          </div>
          <div className="metric">
            <span>Время хода</span>
            {run.status === "running" ? "…" : ms(run.ms)}
          </div>
          <div className="metric">
            <span>Завершено вызовов LLM</span>
            {models.length}
          </div>
          {usage && (
            <div className="metric">
              <span>Токены вход / выход</span>
              {sum("input_tokens")} / {sum("output_tokens")}
            </div>
          )}
          <hr />
          {session?.settings.execute_tests && (
            <p className="data">Папка проекта · {session.id}</p>
          )}
          <h3>Ход выполнения</h3>
          <div className="timeline">
            {run.events.map((e, i) => (
              <TraceRow key={index + "-" + i} event={e} />
            ))}
            {run.status === "running" && (
              <div className="event pending">
                <div className="row">
                  <i>
                    <LoaderCircle />
                  </i>
                  <div>
                    {phase(run)}
                    {run.active?.kind === "llm_client" && (
                      <small>{run.active.name}</small>
                    )}
                  </div>
                </div>
              </div>
            )}
            {run.status === "waiting" && (
              <div className="event waiting">
                <div className="row">
                  <i>
                    <MessageCircleQuestion />
                  </i>
                  Ожидание уточнений
                </div>
              </div>
            )}
          </div>
          {runs.slice(0, index + 1).some((r) => r.questions.length > 0) && (
            <>
              <hr />
              <h3>Уточнения</h3>
              {runs.slice(0, index + 1).map((r, i) => {
                if (!r.questions.length) return null;
                const answer = runs
                  .slice(i + 1, index + 1)
                  .find((n) => n.status === "done" || n.status === "waiting");
                return (
                  <div className="context" key={i}>
                    {answer ? (
                      <>
                        <div className="row">
                          <Check />
                          Ответ получен
                        </div>
                        {answer.text}
                      </>
                    ) : (
                      r.questions.map((q, j) => <p key={j}>{q}</p>)
                    )}
                  </div>
                );
              })}
            </>
          )}
        </div>
      )}
    </aside>
  );
}
