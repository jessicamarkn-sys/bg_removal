import axios from "axios";

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

const apiClient = axios.create({
  baseURL: API_URL,
  timeout: 120000, // 120 seconds; AI processing can be slow.
});

export interface MetadataType {
  total_time: number;
  confidence: number;
  used_matting: boolean;
  timings: Record<string, number>;
  original_size: number[];
}

export interface ApiResponse {
  image: string;
  metadata: MetadataType;
}

export interface BatchResult {
  filename: string;
  image: string;
  time: number;
  confidence: number;
}

export interface BatchResponse {
  results: BatchResult[];
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  segmentation_mode?: string | null;
  device: string;
  gpu_name?: string;
  gpu_memory_used?: string;
  gpu_memory_total?: string;
}

function handleApiError(error: any): never {
  if (axios.isAxiosError(error)) {
    // Timeout.
    if (error.code === "ECONNABORTED") {
      throw new Error(
        "Processing took too long. Try 'fast' quality or a smaller image."
      );
    }

    // Network / server unreachable.
    if (error.code === "ERR_NETWORK" || !error.response) {
      throw new Error("Cannot connect to server. Is the backend running?");
    }

    const status = error.response.status;
    const detail = (error.response.data && error.response.data.detail) as
      | unknown
      | undefined;
    const detailStr = typeof detail === "string" ? detail : undefined;

    if (status === 400) {
      throw new Error(detailStr || "Invalid image file. Please upload JPEG, PNG, or WebP.");
    }
    if (status === 413) {
      throw new Error("File too large. Maximum size is 20MB.");
    }
    if (status === 503) {
      throw new Error(
        "AI model is still loading. Please wait 30 seconds and try again."
      );
    }
    if (status === 500) {
      throw new Error(detailStr || "Server error occurred. Please try again.");
    }

    throw new Error(detailStr || `Server error (${status})`);
  }

  throw new Error("An unexpected error occurred. Please try again.");
}

export async function removeBackground(
  file: File,
  quality: string = "balanced"
): Promise<ApiResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("quality", quality);
  formData.append("output_format", "png");
  formData.append("return_metadata", "true");

  try {
    const response = await apiClient.post<ApiResponse>(
      "/api/remove-background",
      formData
    );
    return response.data;
  } catch (error) {
    handleApiError(error);
  }
}

export async function replaceBackground(
  file: File,
  bgColor: string = "#FFFFFF",
  quality: string = "balanced"
): Promise<ApiResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("bg_color", bgColor);
  formData.append("quality", quality);
  formData.append("return_metadata", "true");

  try {
    const response = await apiClient.post<ApiResponse>(
      "/api/replace-background",
      formData
    );
    return response.data;
  } catch (error) {
    handleApiError(error);
  }
}

export async function batchProcess(
  files: File[],
  quality: string = "fast"
): Promise<BatchResponse> {
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  formData.append("quality", quality);

  try {
    const response = await apiClient.post<BatchResponse>(
      "/api/batch",
      formData
    );
    return response.data;
  } catch (error) {
    handleApiError(error);
  }
}

export async function healthCheck(): Promise<HealthResponse> {
  try {
    const response = await apiClient.get<HealthResponse>("/api/health", {
      timeout: 10000, // 10 seconds for health checks.
    });
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      // Keep this message short and user-friendly for UI.
      throw new Error("Backend health check failed.");
    }
    throw new Error("Backend health check failed.");
  }
}
