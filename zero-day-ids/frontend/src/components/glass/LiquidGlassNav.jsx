'use client';

import React, { useId, useRef, useState } from 'react';
import { defaultItems, defaultShortcut } from './icons.jsx';
import { useGlassMotion, useUnit } from './motion.js';
import { Optics, useMaps } from './Optics.jsx';
import './LiquidGlassNav.css';

export { defaultItems, defaultShortcut, HomeIcon, CaptureIcon, ProfileIcon, ComposeIcon } from './icons.jsx';

const clamp = (v, min, max) => Math.min(max, Math.max(min, v));
const modified = e => e.metaKey || e.ctrlKey || e.shiftKey || e.altKey;
const normalPress = e => e.button === 0 && e.isPrimary && !modified(e);
const propsFor = item => item.href
  ? { href: item.href, target: item.target, rel: item.rel, draggable: false }
  : { type: 'button' };

function Glyph({ icon: Icon }) {
  return <span className="lgn-glyph" aria-hidden="true">
    {React.isValidElement(Icon) ? Icon : <Icon/>}
  </span>;
}

export function LiquidGlassNav({
  items = defaultItems, shortcut = defaultShortcut,
  value, defaultValue, onChange, onShortcut,
  height = 64, itemWidth = 92, gap = 8,
  accent = '#00bfff', color = '#fff', tint = 'rgba(48, 46, 51, .57)',
  blur = 5.2, refraction = 1, motion,
  className = '', style, 'aria-label': label = 'Primary navigation'
}) {
  if (!items.length) return null;
  return <Navigation {...{items, shortcut, value, defaultValue, onChange, onShortcut,
    height, itemWidth, gap, accent, color, tint, blur, refraction, motion, className, style, label}}/>;
}

function Navigation({ items, shortcut, value, defaultValue, onChange, onShortcut, height,
  itemWidth, gap, accent, color, tint, blur, refraction, motion, className, style, label }) {
  const root = useRef(null);
  const gesture = useRef(null), blockClick = useRef(false);
  const uid = 'lgn' + useId().replace(/[^a-zA-Z0-9_-]/g, '');
  const [local, setLocal] = useState(defaultValue ?? items[0].id);
  const [preview, setPreview] = useState(null);
  const index = Math.max(0, items.findIndex(item => item.id === (value ?? local)));
  const slot = Math.max(64, itemWidth), bar = slot * items.length + 20;
  const width = bar + (shortcut ? Math.max(0, gap) + 64 : 0);
  const unit = useUnit(root, width);
  const amount = Math.max(0, refraction) * 24 * unit;
  const textures = useMaps(bar, slot + 22);
  const anim = useGlassMotion({ index, width: bar, slot, unit, amount, motion, textures, uid });
  const Action = shortcut?.href ? 'a' : 'button';

  function start(e, i) {
    if (gesture.current || !normalPress(e)) return;
    blockClick.current = false;
    e.currentTarget.setPointerCapture(e.pointerId);
    const track = anim.rail.current.getBoundingClientRect();
    gesture.current = { id: e.pointerId, i, x: e.clientX,
      target: i, previous: i, pitch: track.width * slot / bar, dragged: false };
    setPreview(i);
    anim.press(i);
  }

  function slide(e) {
    const g = gesture.current;
    if (!g || g.id !== e.pointerId) return;
    const dx = e.clientX - g.x;
    if (!g.dragged && Math.abs(dx) < 4) return;
    g.dragged = true;
    const last = items.length - 1;
    const raw = g.i + dx / g.pitch;
    const pos = clamp(raw, 0, last);
    anim.follow(pos + 0.13 * Math.tanh((raw - pos) * 1.7));
    let next = g.target;
    if (pos > g.previous) next = Math.max(next, Math.round(pos + 0.22));
    if (pos < g.previous) next = Math.min(next, Math.round(pos - 0.22));
    g.previous = pos;
    if (next !== g.target) {
      g.target = clamp(next, 0, last);
      setPreview(g.target);
    }
  }

  function finish(e, cancelled) {
    const g = gesture.current;
    if (!g || g.id !== e.pointerId) return;
    gesture.current = null;
    const r = anim.rail.current.getBoundingClientRect();
    cancelled ||= e.clientY < r.top - 30 || e.clientY > r.bottom + 30 ||
      e.clientX < r.left - 35 || e.clientX > r.right + 35 || !items[g.target];
    setPreview(null);
    anim.release(cancelled ? index : g.target, cancelled);
    blockClick.current = cancelled || g.dragged;
    if (!cancelled && g.dragged) {
      anim.ink.current.children[g.target].click();
    }
  }

  function select(e, item, i) {
    if (e.nativeEvent.isTrusted && e.detail > 0 && blockClick.current) {
      blockClick.current = false;
      e.preventDefault();
      return;
    }
    if (modified(e)) return;
    if (e.detail === 0 && (e.nativeEvent.isTrusted || !blockClick.current)) {
      anim.press(i);
      anim.release(value == null ? i : index);
    }
    if (value == null) setLocal(item.id);
    onChange?.(item.id, item, e);
  }

  const pane = name => textures && amount ? 'url(#' + uid + '-' + name + ')' : 'blur(0px)';
  const image = map => map ? 'url("' + map.edge + '")' : 'none';
  const variables = {
    width: width * height / 64, maxWidth: '100%', height: 64 * unit,
    '--lgn-u': unit + 'px', '--lgn-tint': tint, '--lgn-accent': accent, '--lgn-color': color,
    '--lgn-blur': Math.max(0, blur) * unit + 'px', '--lgn-slot': slot * unit + 'px',
    '--lgn-rail-map': pane('rail'), '--lgn-drop-map': pane('drop'), '--lgn-button-map': pane('button'),
    ...style
  };

  return <nav className={'lgn ' + className} aria-label={label} ref={root} style={variables}>
    <Optics unit={unit} bar={bar} slot={slot} uid={uid} textures={textures} amount={amount} lensRef={anim.lensMap} imageRef={anim.field} warpRef={anim.warp}/>
    <div ref={anim.rail} className="lgn-rail" style={{width: bar * unit}}>
      <div className="lgn-pane" aria-hidden="true" style={{backgroundImage: image(textures?.bar)}}/>
      <div className="lgn-light" aria-hidden="true"/>
      <div className="lgn-drop" ref={anim.drop} aria-hidden="true">
        <div className="lgn-lens" style={{backgroundImage: image(textures?.lens)}}/>
      </div>
      <div className="lgn-ink" ref={anim.ink}>
        {items.map((item, i) => {
          const Control = item.href ? 'a' : 'button';
          return <Control key={item.id} className="lgn-control" {...propsFor(item)}
            data-lit={i === (preview ?? index)} aria-current={i === index ? 'page' : undefined}
            onPointerDown={e => start(e, i)} onPointerMove={slide}
            onPointerUp={e => finish(e, false)} onPointerCancel={e => finish(e, true)}
            onLostPointerCapture={e => finish(e, true)}
            onClick={e => select(e, item, i)}
            onKeyDown={e => {
              if (e.key === 'Escape' && gesture.current) finish({pointerId: gesture.current.id}, true);
              const offset = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
              if (!offset) return;
              e.preventDefault();
              anim.ink.current.children[(i + offset + items.length) % items.length].focus();
            }}>
            <Glyph icon={item.icon}/>
            <span className="lgn-label">{item.label}</span>
          </Control>;
        })}
      </div>
    </div>
    {shortcut && <Action className="lgn-action" ref={anim.shortcut} {...propsFor(shortcut)}
      aria-label={shortcut.label}
      onPointerDown={e => { if (normalPress(e)) anim.action(true); }}
      onPointerLeave={() => anim.action(false)} onPointerUp={() => anim.action(false)}
      onPointerCancel={() => anim.action(false)} onBlur={() => anim.action(false)}
      onClick={e => {
        if (modified(e)) return;
        if (!e.detail) { anim.action(true); anim.action(false); }
        onShortcut?.(shortcut, e);
      }}>
      <span className="lgn-pane" aria-hidden="true" style={{backgroundImage: image(textures?.button)}}/>
      <Glyph icon={shortcut.icon}/>
    </Action>}
  </nav>;
}

export default LiquidGlassNav;
