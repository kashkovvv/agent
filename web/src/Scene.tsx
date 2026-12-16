import { useEffect, useRef } from "react";

// A tiny landscape drawn on an integer grid. One stable seed across sessions.
function paint(c: CanvasRenderingContext2D, tick: number, state: string) {
  c.clearRect(0, 0, 360, 100);
  let seed = 719;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  function box(x: number, y: number, w: number, h: number, color: string) {
    c.fillStyle = color;
    c.fillRect(Math.floor(x), Math.floor(y), w, h);
  }
  const glow = c.createRadialGradient(180, 75, 0, 180, 75, 151);
  glow.addColorStop(0, "#664597");
  glow.addColorStop(0.52, "#302046");
  glow.addColorStop(1, "#100e1500");
  c.fillStyle = glow;
  c.fillRect(0, 0, 360, 100);
  for (let i = 0; i < 145; i++) {
    let x = random() * 340 + 10,
      y = random() * 65;
    box(x, y, 1, 1, random() > 0.84 ? "#c5a5ff" : "#8263b99a");
  }
  for (const [x, y] of [
    [85, 34],
    [231, 31],
    [143, 17],
    [202, 9],
    [284, 45],
    [117, 47],
    [56, 29],
  ]) {
    box(x - 1, y, 3, 1, "#b691fe");
    box(x, y - 2, 1, 5, "#a282ec");
    box(x, y, 1, 1, "#fff");
  }
  for (let y = -10; y <= 10; y++)
    for (let x = -10; x <= 10; x++) {
      if (x * x + y * y <= 104 && (x - 4) ** 2 + (y + 4) ** 2 > 85)
        box(x + 254, y + 21, 1, 1, "#e3ceff");
    }
  for (const [x, y] of [
    [75, 44],
    [121, 33],
    [217, 45],
    [277, 35],
    [114, 52],
    [195, 28],
  ]) {
    for (let j = 0; j < 6; j++)
      box(
        x + random() * 11,
        y - random() * 3,
        Math.floor(random() * 15 + 1),
        1,
        "#9163c04a",
      );
  }
  function ridge(points: number[], color: string, lit: string, depth: number) {
    let offset = 0;
    for (let x = 0; x < 360; x++) {
      const a = (x * (points.length - 1)) / 360,
        i = Math.floor(a),
        delta = points[i + 1] - points[i];
      offset = offset * 0.69 + random() * 2 - 1;
      const y = Math.round(points[i] + delta * (a - i) + offset);
      box(x, y, 1, 100 - y, color);
      if (delta < 0 || random() < 0.14)
        box(x, y, 1, Math.floor(random() * depth) + 1, lit);
    }
  }
  ridge(
    [
      57, 54, 60, 46, 54, 39, 49, 58, 47, 63, 59, 53, 60, 49, 42, 55, 47, 58,
      51, 60, 55,
    ],
    "#46316b",
    "#7551a0",
    4,
  );
  ridge(
    [56, 62, 47, 60, 54, 70, 59, 66, 72, 61, 65, 56, 63, 53, 63, 54, 59],
    "#30234c",
    "#503776",
    3,
  );
  function pine(x: number, y: number, h: number, color: string) {
    box(x, y - h, 1, h, color);
    for (let j = 3; j < h * 0.92; j++) {
      let w = Math.max(
        0,
        Math.floor((j % Math.ceil(h / 4)) * 0.45 + j * 0.11 - random() * 1.7),
      );
      box(x - w, y - h + j, 2 * w + 1, 1, color);
    }
  }
  for (let i = 0; i < 165; i++) {
    let x = random() * 360;
    pine(
      x,
      77 - Math.abs(180 - x) * 0.095,
      5 + Math.floor(random() * 13),
      "#211930",
    );
  }
  ridge([54, 61, 66, 74, 78, 81, 78, 72, 67, 61, 56], "#191425", "#251d37", 3);
  for (let i = 0; i < 86; i++) {
    let x = random() * 360;
    pine(
      x,
      87 - Math.abs(180 - x) * 0.1,
      Math.floor(6 + random() * 19),
      "#161220",
    );
  }
  for (const [x, y, h] of [
    [66, 76, 37],
    [82, 79, 31],
    [97, 78, 24],
    [44, 69, 34],
    [271, 80, 30],
    [288, 71, 41],
    [305, 74, 32],
    [322, 70, 37],
  ])
    pine(x, y, h, "#100e15");
  ridge(
    [64, 72, 75, 81, 79, 73, 71, 74, 80, 78, 76, 71, 66],
    "#100e15",
    "#362348",
    2,
  );
  for (let i = 0; i < 175; i++) {
    let x = Math.floor(180 + (random() - 0.5) * 140);
    let y = 72 + Math.abs(x - 180) * 0.17 + random() * 7;
    box(
      x,
      y,
      1 + Math.floor(random() * 3),
      1,
      random() > 0.82 ? "#865abb" : "#352349",
    );
  }
  for (let i = 0; i < 32; i++) {
    let x = 100 + random() * 158;
    box(x, 62 + random() * 12, 1, 1, random() > 0.5 ? "#ffbf90" : "#db95ff");
  }
  // Same pose as agent.tui._CAT. The star moves independently of the ears.
  const sprite = [
    "   LL        LL",
    "   LPL      LPL",
    "   LPPVVVVVVPPV",
    "  LVVVVVVVVVVVVS",
    "  LVVDDDDDDDDVVS   LL",
    "  LVDDWWDDWWDDVS  LV",
    "  VSDDEEDDEEDVVS LVVV",
    "   VSPPDPPDPPSV    VS",
    "    SSSVVVVSSS    VS",
    "     VVLWWLVVV   VS",
    "     VVVLLVVVVVSVS",
    "    LLLVSSVLLLSSS",
  ];
  const colors: Record<string, string> = {
    L: "#ddbeff",
    P: "#ff9dd3",
    V: "#ab7afb",
    S: "#7040bc",
    D: "#27183f",
    E:
      state === "error"
        ? "#ff928e"
        : state === "permission"
          ? "#ffbf6c"
          : state === "tool"
            ? "#bdaaff"
            : state === "done"
              ? "#89ffac"
              : state === "waiting"
                ? "#ffeeb0"
                : "#82f6ef",
    W: "#f8ffff",
  };
  // A glint catches the cat's eye, followed by an ear flick and a blink.
  const phase = tick % 72;
  const watching = phase >= 14 && phase < 34;
  const blink = phase === 35 || phase === 36 || phase === 63;
  const breath = Math.round(Math.sin((tick * Math.PI) / 18));
  const lift = breath + Number(watching);
  const starX = 211 + Math.round(2 * Math.sin((tick * Math.PI) / 36));
  const starY =
    43 - Math.round(2 * Math.sin((tick * Math.PI) / 24)) - 3 * Number(watching);
  const ray = 4 + Math.round(Math.cos((tick * Math.PI) / 9)) + Number(watching);
  const halo = c.createRadialGradient(starX, starY, 1, starX, starY, 11);
  halo.addColorStop(0, watching ? "#fff6cbba" : "#edd6ff99");
  halo.addColorStop(1, "#e1baff00");
  c.fillStyle = halo;
  c.fillRect(starX - 11, starY - 11, 22, 22);
  box(starX - ray, starY - 1, 2 * ray + 1, 3, colors.W);
  box(starX - 1, starY - ray, 3, 2 * ray + 1, colors.W);
  box(starX - 2, starY - 2, 5, 5, colors.W);
  if (watching) {
    box(starX - 7, starY + 4, 2, 2, colors.L);
    box(starX + 5, starY - 5, 1, 1, colors.W);
  }

  // Keep the neck behind the head as it lifts.
  box(168, 64, 27, 2, colors.V);
  sprite.forEach((row, y) => {
    [...row].forEach((ch, x) => {
      if (ch === " ") return;
      const tail = x >= 16;
      const head = !tail && y <= 8;
      const flick = y < 2 && x >= 12 && [17, 18, 21].includes(phase);
      const wag = tail
        ? Math.round((Math.sin((tick * Math.PI) / 16) * (11 - y)) / 2)
        : 0;
      const px = 153 + 3 * x + wag + Number(flick);
      const py = 39 + 3 * y - (head ? lift : 0) + Number(flick);
      const eye = head && (ch === "W" || ch === "E");
      box(px, py, 3, 3, eye ? colors.D : colors[ch]);
    });
  });
  for (const x of [171, 183]) {
    const left = x + Number(watching);
    const top = 54 - lift - Number(watching);
    if (!blink) box(left, top, 6, 3, colors.W);
    box(left, top + 3, 6, blink ? 1 : 3, colors.E);
  }
}
export function Scene({ state = "idle" }: { state?: string }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx) return;
    if (state !== "idle") ctx.setTransform(1, 0, 0, 1, -156, -30);
    const reduce = matchMedia("(prefers-reduced-motion: reduce)");
    let frame = 0,
      timer = 0;
    const render = () => {
      clearInterval(timer);
      paint(ctx, 0, state);
      if (
        !reduce.matches &&
        !document.hidden &&
        ["idle", "running", "waiting", "tool", "permission"].includes(state)
      )
        timer = window.setInterval(
          () => paint(ctx, ++frame, state),
          state === "tool"
            ? 58
            : state === "running"
              ? 72
              : state === "permission"
                ? 160
                : 100,
        );
    };
    render();
    reduce.addEventListener("change", render);
    document.addEventListener("visibilitychange", render);
    return () => {
      clearInterval(timer);
      reduce.removeEventListener("change", render);
      document.removeEventListener("visibilitychange", render);
    };
  }, [state]);
  return (
    <canvas
      aria-hidden
      ref={canvas}
      width={state === "idle" ? 360 : 64}
      height={state === "idle" ? 100 : 50}
      className={state === "idle" ? "scene" : "tinyCat"}
    />
  );
}
