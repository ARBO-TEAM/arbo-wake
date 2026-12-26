import React, { useEffect, useRef } from 'react';

export interface ChartPoint {
  score: number;
  rms: number;
  triggered: boolean;
}

interface TelemetryChartProps {
  points: ChartPoint[];
  threshold: number;
  isListening: boolean;
  caption: string;
}

const MAX_POINTS = 60;

export const TelemetryChart: React.FC<TelemetryChartProps> = ({
  points,
  threshold,
  isListening,
  caption,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapperRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrapper = wrapperRef.current;
    if (!canvas || !wrapper) return;

    const render = () => {
      const rect = wrapper.getBoundingClientRect();
      const width = Math.max(240, Math.floor(rect.width));
      const height = Math.max(120, Math.floor(rect.height));
      const dpr = Math.min(window.devicePixelRatio || 1, 2);

      if (canvas.width !== Math.floor(width * dpr) || canvas.height !== Math.floor(height * dpr)) {
        canvas.width = Math.floor(width * dpr);
        canvas.height = Math.floor(height * dpr);
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Clear background
      ctx.fillStyle = '#FBF9F5';
      ctx.fillRect(0, 0, width, height);

      const padLeft = 36;
      const padRight = 10;
      const padTop = 12;
      const padBottom = 20;
      const plotW = width - padLeft - padRight;
      const plotH = height - padTop - padBottom;

      // Subtle horizontal reference gridlines
      const yTicks = [0, 0.25, 0.5, 0.75, 1.0];
      ctx.font = '500 10px "IBM Plex Mono", ui-monospace, monospace';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';

      for (const tick of yTicks) {
        const y = padTop + plotH * (1 - tick);
        ctx.strokeStyle = tick === 0 ? '#CFC8B9' : '#EAE5DA';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(padLeft, Math.round(y) + 0.5);
        ctx.lineTo(width - padRight, Math.round(y) + 0.5);
        ctx.stroke();

        if (tick === 0 || tick === 0.5 || tick === 1.0) {
          ctx.fillStyle = '#52554F';
          ctx.fillText(tick.toFixed(1), padLeft - 6, y);
        }
      }

      // Draw frame ticks on x-axis
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillStyle = '#52554F';
      ctx.fillText('-4.8s', padLeft + 14, padTop + plotH + 5);
      ctx.fillText('-2.4s', padLeft + plotW / 2, padTop + plotH + 5);
      ctx.fillText('now', width - padRight - 10, padTop + plotH + 5);

      const visible = points.slice(-MAX_POINTS);
      const count = visible.length;

      // Draw RMS audio energy bars along bottom (subtle editorial tint)
      if (count > 0) {
        const step = plotW / Math.max(1, MAX_POINTS - 1);
        const startOffset = MAX_POINTS - count;
        const barW = Math.max(2, step * 0.55);

        ctx.fillStyle = '#E2DDD2';
        for (let i = 0; i < count; i++) {
          const rmsNorm = Math.min(1, visible[i].rms * 3.2);
          const barH = rmsNorm * (plotH * 0.38);
          const x = padLeft + (startOffset + i) * step - barW / 2;
          const y = padTop + plotH - barH;
          if (barH > 0.5) {
            ctx.fillRect(x, y, barW, barH);
          }
        }
      }

      // Threshold dashed horizontal line
      const thrY = padTop + plotH * (1 - threshold);
      ctx.save();
      ctx.strokeStyle = '#C84B28';
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(padLeft, Math.round(thrY) + 0.5);
      ctx.lineTo(width - padRight, Math.round(thrY) + 0.5);
      ctx.stroke();
      ctx.restore();

      // Probability curve
      if (count >= 1) {
        const step = plotW / Math.max(1, MAX_POINTS - 1);
        const startOffset = MAX_POINTS - count;

        // Subtle fill under curve
        ctx.beginPath();
        for (let i = 0; i < count; i++) {
          const x = padLeft + (startOffset + i) * step;
          const y = padTop + plotH * (1 - Math.min(1, Math.max(0, visible[i].score)));
          if (i === 0) {
            ctx.moveTo(x, padTop + plotH);
            ctx.lineTo(x, y);
          } else {
            ctx.lineTo(x, y);
          }
        }
        const lastX = padLeft + (startOffset + count - 1) * step;
        ctx.lineTo(lastX, padTop + plotH);
        ctx.closePath();
        ctx.fillStyle = isListening ? 'rgba(31, 110, 92, 0.09)' : 'rgba(24, 26, 24, 0.06)';
        ctx.fill();

        // Main stroke, segmented to highlight above-threshold spikes in vermilion
        for (let i = 1; i < count; i++) {
          const prev = visible[i - 1];
          const curr = visible[i];
          const x0 = padLeft + (startOffset + i - 1) * step;
          const y0 = padTop + plotH * (1 - Math.min(1, Math.max(0, prev.score)));
          const x1 = padLeft + (startOffset + i) * step;
          const y1 = padTop + plotH * (1 - Math.min(1, Math.max(0, curr.score)));

          const above = curr.score >= threshold || prev.score >= threshold;
          ctx.strokeStyle = above ? '#C84B28' : isListening ? '#1F6E5C' : '#181A18';
          ctx.lineWidth = above ? 2.25 : 1.6;
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.stroke();
        }

        // Trigger markers
        for (let i = 0; i < count; i++) {
          if (visible[i].triggered) {
            const x = padLeft + (startOffset + i) * step;
            const y = padTop + plotH * (1 - Math.min(1, Math.max(0, visible[i].score)));
            ctx.fillStyle = '#C84B28';
            ctx.beginPath();
            ctx.arc(x, y, 4, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = '#FFFFFF';
            ctx.lineWidth = 1.5;
            ctx.stroke();
          }
        }
      } else {
        // Honest flat baseline when no frames processed yet
        ctx.fillStyle = '#52554F';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.font = '400 12px "Plus Jakarta Sans", sans-serif';
        ctx.fillText('Awaiting audio frames (80 ms chunks)', padLeft + plotW / 2, padTop + plotH * 0.56);
      }

      // Crisp left axis line
      ctx.strokeStyle = '#CFC8B9';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padLeft + 0.5, padTop);
      ctx.lineTo(padLeft + 0.5, padTop + plotH);
      ctx.stroke();
    };

    render();

    const ro = new ResizeObserver(() => render());
    ro.observe(wrapper);
    return () => ro.disconnect();
  }, [points, threshold, isListening]);

  return (
    <div>
      <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px] font-medium text-[#52554F]">
        <span>{caption}</span>
        <span className="inline-flex items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-[2px] w-3 bg-[#181A18]" aria-hidden="true" />
            <span>Score</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 bg-[#E2DDD2]" aria-hidden="true" />
            <span>RMS</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0 w-3 border-t-[1.5px] border-dashed border-[#C84B28]" aria-hidden="true" />
            <span>Thr {threshold.toFixed(2)}</span>
          </span>
        </span>
      </div>
      <div
        ref={wrapperRef}
        className="relative aspect-[16/6.2] min-h-[144px] w-full overflow-hidden rounded-[4px] border border-[#E2DDD2] bg-[#FBF9F5]"
      >
        <canvas
          ref={canvasRef}
          className="block h-full w-full"
          aria-label="Rolling wake-word detection probability and RMS energy chart"
        />
      </div>
    </div>
  );
};
