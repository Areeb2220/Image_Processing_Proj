"use client";

interface Props {
  value: number; // 0..100
  label?: string;
  size?: number;
  strokeWidth?: number;
  color?: string;
  trackColor?: string;
  textClassName?: string;
}

export function ConfidenceRing({
  value,
  label,
  size = 64,
  strokeWidth = 5,
  color = "var(--accent-primary)",
  trackColor = "var(--border-hairline)",
  textClassName = "text-[var(--ink-primary)]",
}: Props) {
  const clamped = Math.max(0, Math.min(100, value));
  const r = (size - strokeWidth) / 2;
  const circ = 2 * Math.PI * r;
  const offset = circ - (clamped / 100) * circ;

  return (
    <div className="relative inline-flex items-center justify-center shrink-0" style={{ width: size, height: size }}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} className="-rotate-90">
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke={trackColor}
          strokeWidth={strokeWidth}
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke={color}
          strokeWidth={strokeWidth}
          strokeLinecap="round"
          strokeDasharray={circ}
          strokeDashoffset={offset}
          style={{ transition: "stroke-dashoffset 0.7s cubic-bezier(0.22, 1, 0.36, 1)" }}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center leading-none">
        <span className={`font-mono font-semibold text-[12.5px] tabular-nums ${textClassName}`}>
          {Math.round(clamped)}%
        </span>
        {label && (
          <span className="text-[8.5px] font-mono text-[var(--ink-muted)] mt-0.5">{label}</span>
        )}
      </div>
    </div>
  );
}
