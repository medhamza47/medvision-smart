import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';

export interface MaskLayer { url: string; color: [number, number, number]; label: string }
export interface MaskCanvasHandle { exportMask(): Promise<Blob | null> }

async function loadImage(url: string): Promise<HTMLImageElement> {
  const img = new Image();
  img.crossOrigin = 'anonymous';          // URL présignées MinIO (CORS autorisé pour l'interface)
  img.src = url;
  await img.decode();
  return img;
}

function tint(img: HTMLImageElement, w: number, h: number, rgb: [number, number, number]): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d')!;
  ctx.drawImage(img, 0, 0, w, h);
  const d = ctx.getImageData(0, 0, w, h);
  for (let i = 0; i < d.data.length; i += 4) {
    const on = d.data[i] > 127;
    d.data[i] = rgb[0]; d.data[i + 1] = rgb[1]; d.data[i + 2] = rgb[2]; d.data[i + 3] = on ? 255 : 0;
  }
  ctx.putImageData(d, 0, 0);
  return c;
}

/**
 * Image échographique avec masques superposés (opacité réglable). En mode édition, le masque `editable`
 * se corrige au pinceau ou à la gomme et peut être exporté en PNG binaire à la taille d'origine.
 */
export const MaskCanvas = forwardRef<MaskCanvasHandle, {
  imageUrl: string; width: number; height: number; layers: MaskLayer[]; editable?: MaskLayer; opacity: number; tool?: 'brush' | 'eraser'; brush?: number;
}>(function MaskCanvas({ imageUrl, width, height, layers, editable, opacity, tool = 'brush', brush = 12 }, ref) {
  const view = useRef<HTMLCanvasElement>(null);
  const edit = useRef<HTMLCanvasElement | null>(null);
  const [base, setBase] = useState<HTMLImageElement | null>(null);
  const [tinted, setTinted] = useState<HTMLCanvasElement[]>([]);
  const drawing = useRef(false);
  const [, force] = useState(0);

  useEffect(() => {
    let alive = true;
    (async () => {
      const img = await loadImage(imageUrl);
      const masks = await Promise.all(layers.map(async l => tint(await loadImage(l.url), width, height, l.color)));
      if (editable) {
        const m = await loadImage(editable.url);
        const c = document.createElement('canvas');
        c.width = width; c.height = height;
        c.getContext('2d')!.drawImage(tint(m, width, height, editable.color), 0, 0);
        edit.current = c;
      } else edit.current = null;
      if (alive) { setBase(img); setTinted(masks); }
    })().catch(console.error);
    return () => { alive = false; };
  }, [imageUrl, width, height, layers, editable]);

  useEffect(() => {
    const ctx = view.current?.getContext('2d');
    if (!ctx || !base) return;
    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(base, 0, 0, width, height);
    ctx.globalAlpha = opacity;
    for (const t of tinted) ctx.drawImage(t, 0, 0);
    if (edit.current) ctx.drawImage(edit.current, 0, 0);
    ctx.globalAlpha = 1;
  });

  function paint(e: React.PointerEvent<HTMLCanvasElement>) {
    if (!drawing.current || !edit.current || !editable) return;
    const r = e.currentTarget.getBoundingClientRect();
    const x = (e.clientX - r.left) * width / r.width, y = (e.clientY - r.top) * height / r.height;
    const ctx = edit.current.getContext('2d')!;
    ctx.globalCompositeOperation = tool === 'eraser' ? 'destination-out' : 'source-over';
    ctx.fillStyle = `rgb(${editable.color.join(',')})`;
    ctx.beginPath(); ctx.arc(x, y, brush * width / r.width, 0, 2 * Math.PI); ctx.fill();
    force(n => n + 1);
  }

  useImperativeHandle(ref, () => ({
    async exportMask() {
      if (!edit.current) return null;
      const src = edit.current.getContext('2d')!.getImageData(0, 0, width, height);
      const out = document.createElement('canvas');
      out.width = width; out.height = height;
      const octx = out.getContext('2d')!;
      const d = octx.createImageData(width, height);
      for (let i = 0; i < src.data.length; i += 4) {
        const v = src.data[i + 3] > 127 ? 255 : 0;
        d.data[i] = d.data[i + 1] = d.data[i + 2] = v; d.data[i + 3] = 255;
      }
      octx.putImageData(d, 0, 0);
      return new Promise(res => out.toBlob(b => res(b), 'image/png'));
    },
  }));

  return (
    <canvas ref={view} width={width} height={height} className={editable ? 'canvas editable' : 'canvas'}
      onPointerDown={e => { drawing.current = true; paint(e); }} onPointerMove={paint}
      onPointerUp={() => { drawing.current = false; }} onPointerLeave={() => { drawing.current = false; }} />
  );
});
