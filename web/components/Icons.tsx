type P = { size?: number };
const base = (size: number) => ({
  width: size,
  height: size,
  viewBox: "0 0 16 16",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.6,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  "aria-hidden": true,
  focusable: false,
});

export const CheckIcon = ({ size = 14 }: P) => (
  <svg {...base(size)}>
    <path d="M3 8.5l3.2 3.2L13 4.8" />
  </svg>
);
export const CrossIcon = ({ size = 14 }: P) => (
  <svg {...base(size)}>
    <path d="M4 4l8 8M12 4l-8 8" />
  </svg>
);
export const SieveIcon = ({ size = 14 }: P) => (
  <svg {...base(size)}>
    <path d="M2 4h12l-3 5v4l-2-1V9z" />
  </svg>
);
export const RetryIcon = ({ size = 14 }: P) => (
  <svg {...base(size)}>
    <path d="M13 8a5 5 0 1 1-1.6-3.7M13 2.5v3h-3" />
  </svg>
);
export const WarnIcon = ({ size = 14 }: P) => (
  <svg {...base(size)}>
    <path d="M8 2.5l6 10.5H2zM8 6.5v3M8 11.3v.2" />
  </svg>
);
export const UploadIcon = ({ size = 18 }: P) => (
  <svg {...base(size)}>
    <path d="M8 11V3M5 6l3-3 3 3M3 13h10" />
  </svg>
);
