const knob = (type: string) =>
  `<div class="knob ${type}"><div class="cap"></div><div class="rot"><i></i></div></div>`;

function tick(parent: HTMLElement, angle: number, major = false) {
  const mark = document.createElement("i");
  mark.className = major ? "tick major" : "tick";
  mark.style.setProperty("--angle", angle + "deg");
  parent.append(mark);
  return mark;
}

function drag(el: HTMLElement, start: (e: PointerEvent) => (e: PointerEvent) => void, end?: () => void) {
  el.onpointerdown = e => {
    if (e.button !== 0 || !e.isPrimary) return;
    el.setPointerCapture(e.pointerId);
    const move = start(e);
    el.onpointermove = event => {
      if (event.pointerId === e.pointerId && el.hasPointerCapture(e.pointerId)) move(event);
    };
  };
  el.onlostpointercapture = () => {
    el.onpointermove = null;
    end?.();
  };
}

export function selector(id: string, attribute: string, step: number) {
  const el = document.getElementById(id)!;
  const buttons = Array.from(el.querySelectorAll("button"));
  const angles = buttons.map((_, i) => (i - (buttons.length - 1) / 2) * step);
  const ticks = angles.map(a => tick(el, a));
  el.insertAdjacentHTML("beforeend", knob("fluted rotor"));
  const rotor = el.querySelector<HTMLElement>(".rotor")!;
  const pointer = rotor.querySelector<HTMLElement>(".rot")!;
  buttons.forEach((b, i) => {
    b.setAttribute("role", "radio");
    b.onkeydown = e => {
      const direction = ["ArrowUp", "ArrowLeft"].includes(e.key) ? -1 :
        ["ArrowDown", "ArrowRight"].includes(e.key) ? 1 : 0;
      if (!direction) return;
      e.preventDefault();
      const next = buttons[i + direction];
      if (next && !next.disabled) {
        next.focus();
        next.click();
      }
    };
  });
  drag(rotor, () => {
    const {left, top, width, height} = rotor.getBoundingClientRect();
    let last = -1;
    return e => {
      const x = e.clientX - left - width / 2;
      const y = top + height / 2 - e.clientY;
      if (Math.hypot(x, y) < 8) return;
      const angle = Math.atan2(x, y) * 180 / Math.PI;
      const i = Math.max(0, Math.min(buttons.length - 1, Math.round((angle - angles[0]) / step)));
      if (last !== i && buttons[i].getAttribute("aria-checked") !== "true") buttons[i].click();
      last = i;
    };
  });
  return (value: string) => buttons.forEach((b, i) => {
    const selected = b.dataset[attribute] === value;
    b.setAttribute("aria-checked", String(selected));
    b.tabIndex = selected ? 0 : -1;
    ticks[i].classList.toggle("current", selected);
    if (selected) pointer.style.transform = `rotate(${angles[i]}deg)`;
  });
}

export function adjust(id: string, initial: number) {
  const el = document.getElementById(id)!;
  const name = el.getAttribute("aria-label")!.toUpperCase();
  el.innerHTML = knob("knurl") + `<span class="lg">${name}</span>`;
  const label = el.querySelector<HTMLElement>(".lg")!;
  const pointer = el.querySelector<HTMLElement>(".rot")!;
  for (let i = 0; i <= 10; i++) tick(el, -135 + 27 * i, i % 5 === 0);
  el.insertAdjacentHTML("beforeend", '<span class="lg dim">0</span><span class="lg dim">10</span>');
  let value = initial;
  let timer = 0;
  function set(n: number) {
    value = Math.min(100, Math.max(0, Math.round(n)));
    el.setAttribute("aria-valuenow", String(value));
    el.setAttribute("aria-valuetext", value + "%");
    pointer.style.transform = `rotate(${-135 + 2.7 * value}deg)`;
  }
  function release() {
    window.clearTimeout(timer);
    timer = window.setTimeout(() => label.textContent = name, 1000);
  }
  function change(n: number, held = false) {
    window.clearTimeout(timer);
    const old = value;
    set(n);
    label.textContent = value + " %";
    if (!held) release();
    if (old !== value) el.dispatchEvent(new Event("input", {bubbles: true}));
  }
  drag(el, e => {
    const base = value;
    change(value, true);
    return event => change(base + (e.clientY - event.clientY) / 1.5, true);
  }, release);
  el.addEventListener("wheel", e => {
    e.preventDefault();
    change(value - Math.sign(e.deltaY));
  }, {passive: false});
  el.onkeydown = e => {
    const positions: Record<string, number> = {ArrowLeft: value - 1, ArrowDown: value - 1,
      ArrowUp: value + 1, ArrowRight: value + 1, Home: 0, End: 100, PageUp: value + 10, PageDown: value - 10};
    if (Object.hasOwn(positions, e.key)) {
      e.preventDefault();
      change(positions[e.key]);
    }
  };
  set(initial);
  return Object.defineProperty(el, "value", {
    get: () => String(value), set: (v: string) => { set(Number(v)); label.textContent = name; }
  }) as HTMLElement & {value: string};
}

export function lever(el: HTMLButtonElement) {
  el.insertAdjacentHTML("beforeend", `
    <span class="lg dim">ON</span>
    <span class="toggle"><i class="nut"></i><i class="bat"></i></span>
    <span class="lg dim">OFF</span>`);
  return (on: boolean) => el.setAttribute("aria-checked", String(on));
}

function slots(id: string, value: string) {
  if (id === "r-delay") {
    if (!value.includes("/")) return value[0] + value.slice(1).padStart(5);
    const [first, second] = value.split("/");
    return first + "/" + second[0] + second.slice(1).padStart(4);
  }
  if (id === "r-phi") return value.padStart(3);
  if (id === "r-tc" && !value) return "  :  :  ";
  return value;
}

export function drum(el: HTMLElement, value: string) {
  if (el.getAttribute("aria-label") === value) return;
  el.setAttribute("aria-label", value);
  const digits = slots(el.id, value);
  const separators = digits.match(/[.:/]/g)?.length ?? 0;
  el.style.setProperty("--slots", String(digits.length - 0.45 * separators));
  el.style.setProperty("--gaps", digits.length + "px");
  if (el.childElementCount !== digits.length) {
    el.replaceChildren(...Array.from(digits, () => document.createElement("span")));
  }
  for (let i = 0; i < digits.length; i++) {
    const slot = el.children[i];
    const prev = slot.lastElementChild;
    const char = digits[i];
    if (prev?.textContent === char) continue;
    slot.classList.toggle("sep", ".:/".includes(char));
    const next = document.createElement("b");
    next.textContent = char;
    if (prev) slot.replaceChildren(prev, next);
    else slot.append(next);
  }
}
