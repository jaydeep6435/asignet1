import React, { useEffect, useState } from 'react';

const clamp = x => Math.min(1, Math.max(0, x));
const bell = x => Math.exp(-x * x);

function maps(width, height, lens = false) {
  const canvas = document.createElement('canvas');
  const h = canvas.height = 192;
  const w = canvas.width = Math.max(h, Math.round(h * width / height));
  const ctx = canvas.getContext('2d');
  const displacement = ctx.createImageData(w, h);
  const edge = ctx.createImageData(w, h);
  const r = h / 2;
  const half = (w - h) / 2;
  for (let j = 0, i = 0; j < h; j++) {
    for (let k = 0; k < w; k++, i += 4) {
      const x = k + 0.5 - w / 2, y = j + 0.5 - r;
      const dx = x - Math.max(-half, Math.min(half, x));
      const len = Math.hypot(dx, y) || 0.001;
      const nx = dx / len, ny = y / len;
      const d = 1 - len / r;
      const bend = d < 0 ? 0 : lens
        ? 0.73 * bell((d - 0.14) / 0.145) - 0.47 * bell(d / 0.068) + 0.07 * bell((d - 0.35) / 0.18)
        : 0.88 * bell((d - 0.088) / 0.13);
      const data = displacement.data;
      data[i] = 127.5 - nx * bend * 127;
      data[i + 1] = 127.5 - ny * bend * 127;
      data[i + 3] = 255;
      if (d < 0) continue;
      const key = clamp((nx * 0.51 + ny * 0.86 + 1) / 2);
      const shine = 0.09 + 0.91 * key ** 3 + 0.29 * (1 - key) ** 5;
      const rim = shine * (0.97 * bell((d - 0.017) / 0.022) + 0.24 * bell((d - 0.065) / 0.09));
      const side = Math.max(0, Math.abs(x) - half - 0.04 * r) / (0.30 * r);
      const band = lens ? 0.81 * clamp((1 - side ** 2 - ((d - 0.135) / 0.079) ** 2) * 3) : 0;
      const a = clamp(rim + band * (1 - rim));
      const e = edge.data;
      for (let c = 0; c < 3; c++) {
        e[i+c] = (([239, 252, 255][c] * rim + [12, 10, 16][c] * band * (1 - rim)) / (a || 1));
      }
      e[i+3] = a * (lens ? 255 : 40);
    }
  }
  ctx.putImageData(displacement, 0, 0);
  const field = canvas.toDataURL();
  ctx.putImageData(edge, 0, 0);
  return { field, edge: canvas.toDataURL() };
}

export function useMaps(barWidth, lensWidth) {
  const [textures, set] = useState(null);
  useEffect(() => {
    set({ bar: maps(barWidth, 64), button: maps(64, 64), lens: maps(lensWidth, 68, true) });
  }, [barWidth, lensWidth]);
  return textures;
}

function Pane({ id, map, amount, w, h, mapRef }) {
  return <filter id={id} x="0%" y="0%" width="100%" height="100%" colorInterpolationFilters="sRGB">
    <feImage ref={mapRef} href={map.field} x="0" y="0" width={w} height={h} preserveAspectRatio="none" result="field"/>
    <feDisplacementMap in="SourceGraphic" in2="field" scale={amount} xChannelSelector="R" yChannelSelector="G"/>
  </filter>;
}

export function Optics({ uid, textures, unit, slot, bar, amount, lensRef, imageRef, warpRef }) {
  if (!textures) return null;
  return <svg className="lgn-defs" width="0" height="0" aria-hidden="true" focusable="false">
    <defs>
      <Pane id={uid + '-rail'} w={bar * unit} h={64 * unit} map={textures.bar} amount={amount * 0.67}/>
      <Pane id={uid + '-button'} w={64 * unit} h={64 * unit} map={textures.button} amount={amount * 0.67}/>
      <Pane mapRef={lensRef} id={uid + '-drop'} w={(slot + 22) * unit} h={68 * unit} map={textures.lens} amount={amount}/>
      <filter id={uid + '-ink'} x="0%" y="0%" width="100%" height="100%"
        primitiveUnits="userSpaceOnUse" colorInterpolationFilters="sRGB">
        <feFlood floodColor="#808080" result="neutral"/>
        <feImage ref={imageRef} href={textures.lens.field} preserveAspectRatio="none" result="window"/>
        <feMerge result="field"><feMergeNode in="neutral"/><feMergeNode in="window"/></feMerge>
        <feDisplacementMap ref={warpRef} in="SourceGraphic" in2="field" scale={0}
          xChannelSelector="R" yChannelSelector="G"/>
      </filter>
    </defs>
  </svg>;
}
