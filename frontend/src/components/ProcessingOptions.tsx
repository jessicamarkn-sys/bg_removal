"use client";

export interface ProcessingOptionsProps {
  quality: string;
  onQualityChange: (quality: string) => void;
}

const QUALITY_OPTIONS = [
  {
    id: "fast",
    name: "Fast",
    time: "~1-2s",
    description: "Good for previews and batch processing",
    icon: "⚡",
  },
  {
    id: "balanced",
    name: "Balanced",
    time: "~3-5s",
    description: "Best quality for most images",
    icon: "⚖️",
  },
  {
    id: "maximum",
    name: "Maximum",
    time: "~5-10s",
    description: "Best for hair, fur, glass, transparency",
    icon: "💎",
  },
] as const;

export default function ProcessingOptions({
  quality,
  onQualityChange,
}: ProcessingOptionsProps) {
  return (
    <section className="mb-6">
      <div className="text-sm text-slate-400 font-medium mb-3">Quality</div>

      <div className="flex flex-col md:flex-row gap-3">
        {QUALITY_OPTIONS.map((option) => {
          const selected = quality === option.id;

          return (
            <button
              key={option.id}
              type="button"
              onClick={() => onQualityChange(option.id)}
              aria-pressed={selected}
              className={[
                "flex-1 border-2 rounded-xl p-4 cursor-pointer transition-all text-left",
                selected
                  ? "bg-indigo-600 border-indigo-300 text-white shadow-lg shadow-indigo-500/25 ring-2 ring-indigo-400/30"
                  : "bg-slate-800/30 border-slate-700 text-slate-300 hover:bg-slate-800/50 hover:border-slate-600",
              ].join(" ")}
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span className="text-lg" aria-hidden="true">
                    {option.icon}
                  </span>
                  <span className="font-semibold">{option.name}</span>
                </div>
                <span className="text-xs bg-slate-700 rounded-full px-2 py-0.5">
                  {option.time}
                </span>
              </div>

              <div
                className={[
                  "mt-2 text-xs",
                  selected ? "text-indigo-200" : "text-slate-400",
                ].join(" ")}
              >
                {option.description}
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
}

