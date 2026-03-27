/* eslint-disable react/jsx-no-useless-fragment */
"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useDropzone } from "react-dropzone";
import toast from "react-hot-toast";

export interface ImageUploaderProps {
  disabled?: boolean;
  onChange: (file: File | null, previewDataUrl: string | null) => void;
}

export default function ImageUploader({
  disabled,
  onChange,
}: ImageUploaderProps) {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);

  const allowedExtensions = useMemo(() => {
    return new Set([
      "png",
      "jpg",
      "jpeg",
      "webp",
      "gif",
      "bmp",
      "tiff",
      "tif",
    ]);
  }, []);

  useEffect(() => {
    // Keep parent in sync with our internal state.
    onChange(file, preview);
  }, [file, preview, onChange]);

  const onDrop = useCallback(
    (acceptedFiles: File[]) => {
      if (!acceptedFiles?.length) {
        toast.error("No file was accepted. Please upload an image.");
        return;
      }
      const nextFile = acceptedFiles[0];

      const typeOk = nextFile.type?.startsWith("image/");
      const ext =
        nextFile.name.includes(".")
          ? nextFile.name.split(".").pop()?.toLowerCase()
          : undefined;
      const extOk = !!ext && allowedExtensions.has(ext);

      // Some browsers (and some formats like HEIC) may report type as
      // application/octet-stream. We accept by extension as a fallback.
      if (!typeOk && !extOk) {
        toast.error("Please upload a valid image file (PNG/JPG/WebP).");
        return;
      }

      const maxMb = 20;
      const maxBytes = maxMb * 1024 * 1024;
      if (nextFile.size > maxBytes) {
        toast.error(`File too large. Max size is ${maxMb}MB.`);
        return;
      }

      // Read as data URL so it persists in state safely.
      const reader = new FileReader();
      reader.onload = () => {
        setFile(nextFile);
        setPreview(typeof reader.result === "string" ? reader.result : null);
      };
      reader.onerror = () => {
        toast.error("Failed to read the image. Please try another file.");
      };
      reader.readAsDataURL(nextFile);
    },
    [allowedExtensions, setFile, setPreview]
  );

  const { getRootProps, getInputProps, isDragActive, open } = useDropzone({
    onDrop,
    multiple: false,
    disabled,
    noClick: true,
    // Let users select images even if the browser doesn't properly set file MIME types.
    // We validate file type by `file.type` + extension inside `onDrop`.
    maxSize: 20 * 1024 * 1024,
  });

  const handleClear = useCallback(() => {
    setFile(null);
    setPreview(null);
  }, []);

  return (
    <section className="mb-6">
      <div className="flex justify-center">
        <div
          {...getRootProps()}
          className={[
            "w-full max-w-2xl rounded-3xl border transition-all p-8 md:p-10",
            disabled
              ? "border-slate-200 bg-slate-100/70 cursor-not-allowed"
              : isDragActive
                ? "border-blue-500/70 bg-white"
                : "border-slate-200 bg-white hover:bg-slate-50",
          ].join(" ")}
          aria-disabled={disabled ? "true" : "false"}
        >
          <input {...getInputProps()} />

          <div className="text-center">
            <div className="text-sm font-medium text-slate-700">
              Upload an image to remove the background
            </div>

            <div className="mt-4 flex items-center justify-center">
              <button
                type="button"
                onClick={() => open()}
                disabled={disabled}
                className={[
                  "px-8 py-3 rounded-full font-semibold transition-all",
                  disabled
                    ? "bg-indigo-900/40 text-indigo-200 cursor-not-allowed"
                    : "bg-blue-600 hover:bg-blue-500 text-white shadow-sm shadow-blue-500/20",
                ].join(" ")}
              >
                Upload Image
              </button>
            </div>

            <div className="mt-3 text-sm text-slate-400">
              or drop a file,
              <span className="ml-1 text-slate-600">paste image or URL</span>
            </div>

            <div className="mt-6">
              {preview ? (
                <div className="mx-auto max-w-sm rounded-2xl overflow-hidden border border-slate-200 bg-white">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={preview}
                    alt="Preview"
                    className="w-full h-auto block"
                  />

                  <div className="p-4 flex items-center justify-between gap-3">
                    <div className="text-sm text-slate-700 truncate max-w-[60%]">
                      {file?.name}
                    </div>
                    <button
                      type="button"
                      onClick={handleClear}
                      disabled={disabled}
                      className="px-4 py-2 rounded-xl bg-slate-100 hover:bg-slate-200 border border-slate-200 text-slate-800 text-sm disabled:opacity-60"
                    >
                      Remove
                    </button>
                  </div>
                </div>
              ) : (
                <div className="mx-auto max-w-sm rounded-2xl border border-slate-200 bg-slate-50 p-6 text-slate-600 text-sm">
                  PNG, JPG, WebP (up to 20MB)
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
