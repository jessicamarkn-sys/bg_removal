"use client";

import React, { useCallback, useState } from "react";
import { Download } from "lucide-react";
import type { MetadataType } from "@/services/api";
import toast from "react-hot-toast";

interface ResultViewerProps {
  originalImage: string | null;
  resultImage: string | null;
  metadata: MetadataType | null;
  processing: boolean;
}

export default function ResultViewer({
  originalImage,
  resultImage,
  metadata,
  processing,
}: ResultViewerProps) {
  const [showCheckerboard, setShowCheckerboard] = useState(true);

  const handleDownload = useCallback(
    (format: "png" | "webp") => {
      if (!resultImage) return;

      // Trigger download of a base64 data URI.
      const link = document.createElement("a");
      link.href = resultImage;
      link.download = `background-removed.${format}`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      toast.success("Image downloaded!");
    },
    [resultImage]
  );

  // Early return: nothing to show.
  if (!originalImage && !resultImage) return null;

  return (
    <section className="mt-6">
      {/* SECTION 1 — TRANSPARENCY TOGGLE */}
      <div className="flex items-center justify-between flex-wrap gap-3 mb-4">
        <label className="flex items-center gap-2 text-sm text-slate-400 cursor-pointer">
          <input
            type="checkbox"
            checked={showCheckerboard}
            onChange={(e) => setShowCheckerboard(e.target.checked)}
            className="accent-indigo-600"
          />
          Transparency grid
        </label>
      </div>

      {/* SECTION 2 — COMPARISON (two fixed-size boxes) */}
      {processing && !resultImage ? (
        <div className="bg-slate-900 rounded-xl p-12 text-center">
          <div className="spinner" />
          <p className="mt-3 text-slate-300">Processing...</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {/* Original Image Panel */}
          <div className="bg-slate-900 rounded-xl overflow-hidden">
            <div className="px-4 py-2 border-b border-slate-800">
              <span className="text-sm text-slate-400">Original</span>
            </div>

            <div className="p-2">
              <div className="h-[420px] w-full rounded-lg overflow-hidden bg-slate-950/30 flex items-center justify-center">
                {originalImage ? (
                  <img
                    src={originalImage}
                    alt="Original"
                    className="w-full h-full object-contain"
                  />
                ) : null}
              </div>
            </div>
          </div>

          {/* Result Image Panel */}
          <div className="bg-slate-900 rounded-xl overflow-hidden">
            <div className="px-4 py-2 border-b border-slate-800">
              <span className="text-sm text-slate-400">
                Background Removed
              </span>
            </div>

            <div className="p-2">
              <div
                className={[
                  "h-[420px] w-full rounded-lg overflow-hidden bg-slate-950 flex items-center justify-center",
                  showCheckerboard ? "checkerboard" : "",
                ].join(" ")}
              >
                {resultImage ? (
                  <img
                    src={resultImage}
                    alt="Result"
                    className="w-full h-full object-contain"
                  />
                ) : null}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* SECTION 3 — METADATA DISPLAY */}
      {metadata && (
        <div className="flex flex-wrap gap-x-6 gap-y-2 mt-4 text-sm text-slate-400">
          <span>⏱️ {metadata.total_time.toFixed(2)}s</span>
          <span>🎯 {(metadata.confidence * 100).toFixed(1)}% confidence</span>
          <span>
            🔬 {metadata.used_matting ? "Matting applied" : "Direct mask"}
          </span>
          <span>
            📐 {metadata.original_size[0]}×{metadata.original_size[1]}
          </span>
        </div>
      )}

      {/* SECTION 4 — DOWNLOAD BUTTONS */}
      {resultImage && (
        <div className="flex gap-3 mt-4">
          <button
            type="button"
            onClick={() => handleDownload("png")}
            className="flex items-center gap-2 bg-indigo-600 hover:bg-indigo-700 text-white px-6 py-2.5 rounded-xl font-medium transition-all"
          >
            <Download size={18} />
            Download PNG
          </button>

          <button
            type="button"
            onClick={() => handleDownload("webp")}
            className="flex items-center gap-2 bg-slate-800 hover:bg-slate-700 text-slate-300 px-6 py-2.5 rounded-xl font-medium transition-all border border-slate-700"
          >
            <Download size={18} />
            Download WebP
          </button>
        </div>
      )}
    </section>
  );
}

