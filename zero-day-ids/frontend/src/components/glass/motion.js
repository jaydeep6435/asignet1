import { useEffect, useLayoutEffect, useRef, useState } from 'react';

export const layoutEffect = typeof window !== 'undefined' ? useLayoutEffect : useEffect;
const clamp = (x, min, max) => Math.max(min, Math.min(max, x));

export const defaults = {
  speed: 1,          // time multiplier for all spring frequencies
  travel: 24,        // rad/s
  damping: 0.83,     // travel damping ratio
  follow: 42,        // tracking frequency during a drag
  lift: 26,
  release: 23,
  hold: 125,         // minimum lift before a quick tap settles (ms)
  stretch: 0.055,    // maximum additional lens width from velocity
  swell: 0.052,      // whole rail grows around its centre
  shortcutScale: 1.09
};

export function useUnit(root, width) {
  const [unit, setUnit] = useState(1);
  layoutEffect(() => {
    const node = root.current;
    const measure = () => setUnit(parseFloat(getComputedStyle(node).width) / width || 1);
    measure();
    const obs = new ResizeObserver(measure);
    obs.observe(node);
    return () => obs.disconnect();
  }, [root, width]);
  return unit;
}

function spring(value) {
  return { value, goal: value, velocity: 0 };
}

function step(s, frequency, damping, dt, instant) {
  if (!instant) {
    const acceleration = frequency ** 2 * (s.goal - s.value) - 2 * damping * frequency * s.velocity;
    s.velocity += dt * acceleration;
    s.value += dt * s.velocity;
    if (Math.abs(s.goal - s.value) > 0.0002 || Math.abs(s.velocity) > 0.004) return;
  }
  s.value = s.goal;
  s.velocity = 0;
}

export function useGlassMotion({ index, width, slot, unit, amount, motion, textures, uid }) {
  const rail = useRef(null), drop = useRef(null), ink = useRef(null);
  const lensMap = useRef(null), shortcut = useRef(null), field = useRef(null), warp = useRef(null);
  const model = useRef(null);
  if (!model.current) model.current = {
    pos: spring(index), lift: spring(0), action: spring(0), drag: false, down: false,
    until: 0, actionUntil: 0, actionDown: false, frame: 0, prev: 0
  };
  const m = model.current;
  const config = useRef(null);
  const move = useRef(null);
  function wake() {
    if (!m.frame) {
      m.prev = performance.now();
      m.frame = requestAnimationFrame(t => move.current(t));
    }
  }

  function paint() {
    const v = m.pos.value;
    const p = clamp(m.lift.value, 0, 1.08);
    const { stretch, swell, shortcutScale } = config.current;
    const speed = Math.min(1, Math.abs(m.pos.velocity) / 8);
    const last = (width - 20) / slot - 1;
    const leftEdge = last > 0 ? clamp(1 - v * 3, 0, 1) : 0;
    const rightEdge = last > 0 ? clamp(1 - (last - v) * 3, 0, 1) : 0;
    const x = 10 + (v + 0.5) * slot + 1.3 * p * (rightEdge - leftEdge);
    drop.current.style.setProperty('--lgn-left', String(leftEdge));
    drop.current.style.setProperty('--lgn-right', String(rightEdge));
    const w = (slot + 10 + 12 * p) * (1 + speed * stretch * p);
    const h = 56 + 12 * p - 2 * speed * p;
    const left = x - w / 2, top = (64 - h) / 2;
    rail.current.style.transform = 'scale(' + (1 + swell * p) + ')';
    rail.current.style.setProperty('--lgn-p', String(Math.min(1, p)));
    rail.current.style.setProperty('--lgn-x', x * unit + 'px');
    Object.assign(drop.current.style, {
      width: w * unit + 'px', height: h * unit + 'px',
      transform: 'translate3d(' + left * unit + 'px,' + top * unit + 'px,0)'
    });
    if (shortcut.current) {
      shortcut.current.style.setProperty('--lgn-q', String(m.action.value));
      shortcut.current.style.transform = 'scale(' + (1 + (shortcutScale - 1) * m.action.value) + ')';
    }
    if (!field.current || !warp.current) return;
    for (const [name, n] of Object.entries({x: left, y: top, width: w, height: h})) {
      const size = String(n * unit);
      field.current.setAttribute(name, size);
      if ((name === 'width' || name === 'height') && lensMap.current.getAttribute(name) !== size) {
        lensMap.current.setAttribute(name, size);
      }
    }
    warp.current.setAttribute('scale', String(p * amount * 0.63));
    ink.current.style.filter = p > 0.002 && amount ? 'url(#' + uid + '-ink)' : 'none';
  }

  function advance(t) {
    m.frame = 0;
    const a = config.current;
    m.lift.goal = +(m.down || t < m.until);
    m.action.goal = +(m.actionDown || t < m.actionUntil);
    const dt = clamp((t - m.prev) / 1000, 0, 0.064) * clamp(a.speed, 0.1, 5);
    m.prev = t;
    const count = Math.max(1, Math.ceil(dt * 240));
    for (let i = 0; i < count; i++) {
      step(m.pos, m.drag ? a.follow : a.travel, m.drag ? 0.93 : a.damping, dt/count, m.reduce);
      step(m.lift, m.lift.goal ? a.lift : a.release, 0.79, dt/count, m.reduce);
      step(m.action, a.lift, 0.68, dt/count, m.reduce);
    }
    paint();
    if ([m.pos, m.lift, m.action].some(s => s.value !== s.goal) ||
      (!m.down && t < m.until) || (!m.actionDown && t < m.actionUntil)) {
      m.frame = requestAnimationFrame(time => move.current(time));
    }
  }

  layoutEffect(() => {
    const media = matchMedia('(prefers-reduced-motion: reduce)');
    const change = () => { m.reduce = media.matches; wake(); };
    change();
    media.addEventListener('change', change);
    return () => {
      media.removeEventListener('change', change);
      cancelAnimationFrame(m.frame);
      m.frame = 0;
    };
  }, [m]);
  layoutEffect(() => {
    const a = { ...defaults, ...motion };
    a.speed = clamp(a.speed, 0.1, 5);
    a.damping = clamp(a.damping, 0.1, 1.5);
    for (const key of ['travel','lift','release','follow']) a[key] = clamp(a[key], 1, 90);
    config.current = a;
    move.current = advance;
    paint();
  });
  layoutEffect(() => {
    if (!m.down) {
      if (m.pos.goal !== index && !m.reduce) m.until = performance.now() + config.current.hold / config.current.speed;
      m.pos.goal = index;
    }
    wake();
  }, [index, unit, width, textures]);

  return {
    rail, drop, ink, shortcut, field, warp, lensMap,
    press(i) {
      m.down = true;
      m.pos.goal = i;
      m.until = performance.now() + config.current.hold / config.current.speed;
      wake();
    },
    follow(i) {
      m.drag = true;
      m.pos.goal = i;
      wake();
    },
    release(i, cancelled = false) {
      m.down = m.drag = false;
      m.pos.goal = i;
      if (cancelled) m.until = 0;
      wake();
    },
    action(down) {
      m.actionDown = down;
      if (down) m.actionUntil = performance.now() + config.current.hold / config.current.speed;
      wake();
    }
  };
}
