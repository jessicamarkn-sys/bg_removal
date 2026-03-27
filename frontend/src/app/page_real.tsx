"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import toast from "react-hot-toast";

import Header from "@/components/Header";
import ImageUploader from "@/components/ImageUploader";
import ProcessingOptions from "@/components/ProcessingOptions";
import ResultViewer from "@/components/ResultViewer";
import { healthCheck, removeBackground } from "@/services/api";
import type { ApiResponse, HealthResponse, MetadataType } from "@/services/api";

type Quality = "fast" | "balanced" | "maximum";

export default function PageReal() {
  const [quality, setQuality] = useState<Quality>("balanced");

  const [originalFile, setOriginalFile] = useState<File | null>(null);
  const [originalImage, setOriginalImage] = useState<string | null>(null);

  const [resultImage, setResultImage] = useState<string | null>(null);
  const [metadata, setMetadata] = useState<MetadataType | null>(null);
  const [processing, setProcessing] = useState(false);

  const [backendStatus, setBackendStatus] = useState<string>(
    "Checking backend..."
  );
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [lastCheckedAt, setLastCheckedAt] = useState<number | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);

  const handleUploaderChange = useCallback(
    (file: File | null, preview: string | null) => {
      setOriginalFile(file);
      setOriginalImage(preview);
      setResultImage(null);
      setMetadata(null);
    },
    []
  );

  useEffect(() => {
    // Initial health check on mount.
    let cancelled = false;
    const run = async () => {
      try {
        setBackendError(null);
        setBackendStatus("Checking backend...");
        const h = await healthCheck();
        if (cancelled) return;
        setHealth(h);
        setLastCheckedAt(Date.now());
        setBackendStatus(
          h.model_loaded
            ? h.segmentation_mode === "offline-fallback"
              ? `Backend connected (${h.device}, offline fallback)`
              : `Backend connected (${h.device}, model loaded)`
            : `Backend starting (${h.device}, loading model)`
        );
      } catch (e: any) {
        if (cancelled) return;
        setHealth(null);
        setLastCheckedAt(Date.now());
        setBackendError(e?.message || "Backend health check failed.");
        setBackendStatus("Backend not reachable");
      }
    };

    run();
    return () => {
      cancelled = true;
    };
  }, []);

  const verifyBackend = useCallback(async () => {
    try {
      setBackendError(null);
      setBackendStatus("Checking backend...");
      const h = await healthCheck();
      setHealth(h);
      setLastCheckedAt(Date.now());
      setBackendStatus(
        h.model_loaded
          ? h.segmentation_mode === "offline-fallback"
            ? `Backend connected (${h.device}, offline fallback)`
            : `Backend connected (${h.device}, model loaded)`
          : `Backend starting (${h.device}, loading model)`
      );
    } catch (e: any) {
      setHealth(null);
      setLastCheckedAt(Date.now());
      setBackendError(e?.message || "Backend health check failed.");
      setBackendStatus("Backend not reachable");
    }
  }, []);

  const canProcess = useMemo(() => {
    return !!originalFile && !processing;
  }, [originalFile, processing]);

  const handleQualityChange = useCallback(
    (q: string) => {
      setQuality(q as Quality);
    },
    [setQuality]
  );

  const handleProcess = useCallback(async () => {
    if (!originalFile) {
      toast.error("Upload an image first.");
      return;
    }

    setProcessing(true);
    setBackendStatus("Processing...");
    setResultImage(null);
    setMetadata(null);

    try {
      const resp: ApiResponse = await removeBackground(originalFile, quality);
      setResultImage(resp.image);
      setMetadata(resp.metadata);
      setBackendStatus("Done");
      toast.success("Background removed!");
    } catch (e: any) {
      setBackendStatus("Backend error");
      toast.error(e?.message || "Failed to process image.");
    } finally {
      setProcessing(false);
    }
  }, [originalFile, quality]);

  return (
    <main className="min-h-screen p-6 md:p-10 max-w-5xl mx-auto">
      <Header />

      <div className="mb-6 flex items-center justify-between flex-wrap gap-3">
        <div className="text-sm">
          <span className="text-slate-400">Backend:</span>{" "}
          <span className="inline-flex items-center gap-2">
            <span
              className={[
                "inline-block w-2.5 h-2.5 rounded-full",
                backendStatus === "Backend not reachable"
                  ? "bg-red-500"
                  : backendStatus === "Checking backend..."
                    ? "bg-amber-400"
                    : "bg-emerald-400",
              ].join(" ")}
              aria-hidden="true"
            />
            <span
              className={
                backendStatus === "Backend not reachable"
                  ? "text-red-300"
                  : backendStatus === "Checking backend..."
                    ? "text-amber-200"
                    : "text-emerald-300"
              }
            >
              {backendStatus}
            </span>
          </span>
          {health && (
            <div className="mt-1 text-xs text-slate-400">
              Device: {health.device} • Segmentation:{" "}
              {health.segmentation_mode === "offline-fallback"
                ? "offline fallback"
                : "BiRefNet"}{" "}
              • Model loaded: {health.model_loaded ? "yes" : "no"}{" "}
              {lastCheckedAt ? `• checked ${new Date(lastCheckedAt).toLocaleTimeString()}` : ""}
            </div>
          )}
          {backendError && !health && (
            <div className="mt-1 text-xs text-red-200">{backendError}</div>
          )}
        </div>

        <button
          type="button"
          onClick={verifyBackend}
          className="text-sm text-slate-300 hover:text-white px-3 py-2 rounded-xl border border-slate-800/60 hover:border-slate-700 transition-all"
        >
          Verify backend
        </button>
        <div className="text-sm text-slate-500">
          Quality mode affects speed/accuracy.
        </div>
      </div>

      <ImageUploader disabled={processing} onChange={handleUploaderChange} />

      <ProcessingOptions quality={quality} onQualityChange={handleQualityChange} />

      <section className="mb-6">
        <button
          type="button"
          onClick={handleProcess}
          disabled={!canProcess}
          className={[
            "w-full md:w-auto flex items-center justify-center gap-2 px-8 py-3 rounded-xl font-medium transition-all",
            canProcess
              ? "bg-indigo-600 hover:bg-indigo-700 text-white"
              : "bg-slate-800 text-slate-400 cursor-not-allowed",
          ].join(" ")}
        >
          {processing ? "Processing..." : "Remove Background"}
        </button>
      </section>

      <ResultViewer
        originalImage={originalImage}
        resultImage={resultImage}
        metadata={metadata}
        processing={processing}
      />
    </main>
  );
}

